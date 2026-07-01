"""
api/intake_api.py
==================
Two-phase REST API for the medical scribe pipeline.

Phase 1  POST /transcribe
    Team 2 sends audio → model transcribes → returns transcript + sample_id.
    Ground truth is NOT required at this point.

Phase 2  POST /ground-truth
    Clinician/Team 2 sends the verified text for a previously transcribed
    audio using the sample_id returned in Phase 1.
    System pairs prediction with ground truth, logs errors, updates the
    medical term bank.

Additional endpoints:
    GET  /status/{sample_id}      — check status of a sample
    GET  /bank/summary            — medical term bank stats
    GET  /bank/top-errors         — most frequent error terms
    GET  /health                  — liveness check

Run with:
    uvicorn api.intake_api:app --reload --port 8000

FIX: Removed deprecated processor.get_decoder_prompt_ids() — replaced with
     language/task kwargs passed directly to model.generate(). This fixes
     the DeprecationWarning/crash on transformers >= 4.45.
"""

import io
import sys
import uuid
import json
import numpy as np
import soundfile as sf
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "med_lora"))
sys.path.insert(0, str(ROOT / "whisperFineTuning"))
sys.path.insert(0, str(ROOT / "error_bank"))

from error_bank import log_errors, correct_transcript, get_top_errors, get_summary

STORE_FILE   = ROOT / "data" / "transcript_store.json"
INCOMING_DIR = ROOT / "data" / "incoming"
INCOMING_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Med Scribe API",
    description="Audio transcription intake + async ground truth submission",
    version="1.0.0",
)


# ── Store helpers ─────────────────────────────────────────────────────────────

def load_store() -> dict:
    if STORE_FILE.exists():
        return json.loads(STORE_FILE.read_text())
    return {}


def save_store(store: dict) -> None:
    STORE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STORE_FILE.write_text(json.dumps(store, indent=2))


# ── Model loader — lazy, loaded once on first request ────────────────────────

_model_cache: dict = {}


def get_model():
    if _model_cache:
        return _model_cache["processor"], _model_cache["model"]

    import torch
    from step3_load_whisper import load_whisper
    from step4_attach_lora  import attach_lora

    processor, model = load_whisper()

    checkpoint_dir = ROOT / "checkpoints" / "best"
    if checkpoint_dir.exists():
        print(f"[model] Loading trained LoRA from {checkpoint_dir}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(checkpoint_dir))
    else:
        print("[model] No checkpoint found — using base Whisper + fresh LoRA")
        model = attach_lora(model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)
    model.eval()

    _model_cache["processor"] = processor
    _model_cache["model"]     = model
    _model_cache["device"]    = device
    return processor, model


# ── Transcription helper ──────────────────────────────────────────────────────

def transcribe_audio_bytes(audio_bytes: bytes) -> str:
    import torch
    import librosa

    processor, model = get_model()
    device = _model_cache["device"]

    arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if sr != 16_000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16_000)

    input_features = processor(
        arr, sampling_rate=16_000, return_tensors="pt"
    ).input_features.to(device)

    with torch.no_grad():
        # FIX: language/task as kwargs — replaces deprecated get_decoder_prompt_ids()
        # which crashes on transformers >= 4.45
        predicted_ids = model.generate(
            input_features=input_features,
            language="en",
            task="transcribe",
            max_new_tokens=225,
            num_beams=1,
            no_repeat_ngram_size=3,
        )

    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()


# ── Phase 1 — Audio intake ────────────────────────────────────────────────────

@app.post("/transcribe", summary="Phase 1: Submit audio for transcription")
async def transcribe(audio: UploadFile = File(..., description="Audio file (.wav/.mp3/.m4a)")):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(400, "Empty audio file")

    sample_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    audio_path = INCOMING_DIR / f"{sample_id}.wav"
    audio_path.write_bytes(audio_bytes)

    try:
        prediction = transcribe_audio_bytes(audio_bytes)
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}")

    corrected, corrections_applied = correct_transcript(prediction)

    store = load_store()
    store[sample_id] = {
        "sample_id"           : sample_id,
        "timestamp"           : timestamp,
        "filename"            : audio.filename,
        "prediction"          : prediction,
        "corrected_prediction": corrected,
        "corrections_applied" : corrections_applied,
        "ground_truth"        : None,
        "status"              : "pending_ground_truth",
        "wer"                 : None,
    }
    save_store(store)

    return JSONResponse({
        "sample_id"           : sample_id,
        "transcript"          : prediction,
        "corrected_transcript": corrected,
        "corrections_applied" : corrections_applied,
        "status"              : "pending_ground_truth",
        "message"             : "Submit ground truth via POST /ground-truth when available",
    })


# ── Phase 2 — Ground truth submission ────────────────────────────────────────

@app.post("/ground-truth", summary="Phase 2: Submit verified ground truth for a sample")
async def submit_ground_truth(
    sample_id   : str = Form(..., description="sample_id returned from /transcribe"),
    ground_truth: str = Form(..., description="Clinician-verified transcript"),
):
    store = load_store()

    if sample_id not in store:
        raise HTTPException(404, f"sample_id '{sample_id}' not found. Did you call /transcribe first?")

    if store[sample_id]["status"] == "complete":
        raise HTTPException(409, f"Ground truth for '{sample_id}' already submitted.")

    prediction = store[sample_id]["prediction"]

    bank = log_errors(predicted=prediction, reference=ground_truth, audio_id=sample_id)

    import jiwer
    sample_wer = round(jiwer.wer(ground_truth.lower(), prediction.lower()), 4)

    store[sample_id]["ground_truth"] = ground_truth
    store[sample_id]["wer"]          = sample_wer
    store[sample_id]["status"]       = "complete"
    store[sample_id]["gt_timestamp"] = datetime.now(timezone.utc).isoformat()
    save_store(store)

    top_errors = get_top_errors(5)

    return JSONResponse({
        "sample_id"   : sample_id,
        "prediction"  : prediction,
        "ground_truth": ground_truth,
        "wer"         : sample_wer,
        "status"      : "complete",
        "bank_summary": bank["summary"],
        "top_5_errors": [{"term": t, "errors": c} for t, c in top_errors],
    })


# ── Status / info endpoints ───────────────────────────────────────────────────

@app.get("/status/{sample_id}", summary="Check sample status")
async def get_status(sample_id: str):
    store = load_store()
    if sample_id not in store:
        raise HTTPException(404, f"sample_id '{sample_id}' not found")
    r = store[sample_id]
    return {
        "sample_id"   : sample_id,
        "status"      : r["status"],
        "prediction"  : r["prediction"],
        "ground_truth": r["ground_truth"],
        "wer"         : r["wer"],
        "timestamp"   : r["timestamp"],
    }


@app.get("/bank/summary", summary="Medical term bank summary")
async def bank_summary():
    return get_summary()


@app.get("/bank/top-errors", summary="Most frequently misrecognised medical terms")
async def bank_top_errors(n: int = 20):
    return [{"term": t, "error_count": c} for t, c in get_top_errors(n)]


@app.get("/health")
async def health():
    return {"status": "ok", "service": "med-scribe-api"}
