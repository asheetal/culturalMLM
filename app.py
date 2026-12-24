import csv
from collections import OrderedDict
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import snapshot_download
from pydantic import BaseModel
from transformers import AutoModelForMaskedLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
VAD_PATH = BASE_DIR / "data" / "NRC-VAD-Lexicon.txt"
SADCAT_PATH = BASE_DIR / "data" / "SADCAT.tsv"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"

MODEL_REPOS = [
    "dmis-lab/UltraBERT-380M",
    "bert-large-uncased",
    "roberta-large",
]
MAX_CACHED_MODELS = 2
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE.startswith("cuda") else torch.float32

app = FastAPI(title="Love Trends VAD + SCM Scorer (Replication)")

VAD: dict[str, tuple[float, float, float]] = {}
with VAD_PATH.open("r", encoding="utf-8") as f:
    for row in csv.reader(f, delimiter="\t"):
        if len(row) >= 4 and row[0].lower() != "word":
            VAD[row[0].strip().lower()] = (float(row[1]), float(row[2]), float(row[3]))

SADCAT: dict[str, tuple[int, int, float, float]] = {}
if SADCAT_PATH.exists():
    with SADCAT_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            w = row["word"].strip().lower()
            w_dict = int(float(row["Warmth_dict"]))
            c_dict = int(float(row["Competence_dict"]))
            if w_dict or c_dict:
                SADCAT[w] = (
                    w_dict,
                    c_dict,
                    float(row["Warmth_dir"]),
                    float(row["Competence_dir"]),
                )

MODEL_CACHE: OrderedDict[str, tuple[AutoTokenizer, AutoModelForMaskedLM]] = OrderedDict()


def local_model_dir(model_name: str) -> Path:
    return MODELS_DIR / model_name.split("/")[-1]


def ensure_models_downloaded():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id in MODEL_REPOS:
        dest = local_model_dir(repo_id)
        if not (dest / "config.json").exists():
            print(f"Downloading {repo_id} -> {dest} ...")
            snapshot_download(repo_id=repo_id, local_dir=str(dest))


def resolve_model_path(model_name: str) -> str:
    short_name = model_name.split("/")[-1]
    dest = (MODELS_DIR / short_name).resolve()
    if dest.parent != MODELS_DIR.resolve() or not (dest / "config.json").exists():
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_name}")
    return str(dest)


def get_model(model_name: str):
    if model_name in MODEL_CACHE:
        MODEL_CACHE.move_to_end(model_name)
        return MODEL_CACHE[model_name]

    path = resolve_model_path(model_name)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    mdl = AutoModelForMaskedLM.from_pretrained(
        path, torch_dtype=DTYPE, trust_remote_code=True
    ).to(DEVICE).eval()

    if len(MODEL_CACHE) >= MAX_CACHED_MODELS:
        _, (_, old_mdl) = MODEL_CACHE.popitem(last=False)
        del old_mdl
        if DEVICE.startswith("cuda"):
            torch.cuda.empty_cache()

    MODEL_CACHE[model_name] = (tok, mdl)
    return tok, mdl


class ScoreRequest(BaseModel):
    model: str = "dmis-lab/UltraBERT-380M"
    sentence: str
    top_n: int = 50


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
def list_models():
    local = sorted(
        p.name for p in MODELS_DIR.iterdir()
        if p.is_dir() and (p / "config.json").exists()
    ) if MODELS_DIR.exists() else []
    baseline_short = {r.split("/")[-1] for r in MODEL_REPOS}
    extra = [m for m in local if m not in baseline_short]
    return {"models": MODEL_REPOS + extra, "vad_entries": len(VAD), "sadcat_entries": len(SADCAT)}


@app.post("/api/score")
def score_sentence(req: ScoreRequest):
    tok, mdl = get_model(req.model)
    text = req.sentence.replace("[MASK]", tok.mask_token).replace("<mask>", tok.mask_token)
    if text.count(tok.mask_token) != 1:
        raise HTTPException(status_code=400, detail="Sentence must contain exactly one [MASK] token.")

    inputs = tok(text, return_tensors="pt").to(DEVICE)
    mask_positions = (inputs["input_ids"][0] == tok.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_positions) != 1:
        raise HTTPException(status_code=400, detail="Could not isolate single mask position.")
    mpos = mask_positions[0].item()

    with torch.no_grad():
        logits = mdl(**inputs).logits[0, mpos].float()
        probs = torch.softmax(logits, dim=-1)

    top_k = max(1, min(req.top_n, 500))
    vals, idxs = torch.topk(probs, top_k)

    tokens_out = []
    matched_mass = 0.0
    total_top_mass = 0.0
    v_sum = a_sum = d_sum = 0.0
    w_mass = c_mass = 0.0
    w_sum = c_sum = 0.0

    for p_tensor, idx_tensor in zip(vals, idxs):
        p = float(p_tensor.item())
        raw_tok = tok.decode([int(idx_tensor.item())])
        clean_word = raw_tok.strip().lower()
        total_top_mass += p
        is_alpha = clean_word.isalpha()
        vad_scores = VAD.get(clean_word) if is_alpha else None
        scm_scores = SADCAT.get(clean_word) if is_alpha else None

        in_vad = vad_scores is not None
        if in_vad:
            v, a, d = vad_scores
            matched_mass += p
            v_sum += p * v
            a_sum += p * a
            d_sum += p * d
        else:
            v = a = d = None

        w_dir = c_dir = None
        if scm_scores is not None:
            w_dict, c_dict, wd, cd = scm_scores
            if w_dict:
                w_mass += p
                w_sum += p * wd
                w_dir = wd
            if c_dict:
                c_mass += p
                c_sum += p * cd
                c_dir = cd

        tokens_out.append({
            "token": raw_tok,
            "word": clean_word,
            "prob": round(p, 6),
            "in_vad": in_vad,
            "valence": v,
            "arousal": a,
            "dominance": d,
            "warmth": w_dir,
            "competence": c_dir,
        })

    agg = None
    if matched_mass > 0 or w_mass > 0 or c_mass > 0:
        agg = {
            "valence": round(v_sum / matched_mass, 4) if matched_mass > 0 else None,
            "arousal": round(a_sum / matched_mass, 4) if matched_mass > 0 else None,
            "dominance": round(d_sum / matched_mass, 4) if matched_mass > 0 else None,
            "matched_mass": round(matched_mass, 4),
            "top_n_mass": round(total_top_mass, 4),
            "coverage_ratio": round(matched_mass / total_top_mass, 4) if total_top_mass > 0 else 0.0,
            "warmth": round(w_sum / w_mass, 4) if w_mass > 0 else None,
            "competence": round(c_sum / c_mass, 4) if c_mass > 0 else None,
            "warmth_mass": round(w_mass, 4),
            "competence_mass": round(c_mass, 4),
        }

    return {
        "model": req.model,
        "sentence": req.sentence,
        "top_n": top_k,
        "aggregate": agg,
        "tokens": tokens_out,
    }

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

if __name__ == "__main__":
    ensure_models_downloaded()
    uvicorn.run(app, host="127.0.0.1", port=8090)
