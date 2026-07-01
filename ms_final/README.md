# Med Scribe — Full Pipeline

End-to-end clinical transcription system: Whisper + LoRA fine-tuning on
`Na0s/Primock_med`, with a two-phase API for live audio intake and async
ground truth submission, a growing medical term bank, and offline validation.

---

## Project structure

```
med_scribe/
│
├── med_lora/                        ← Team B code (UNCHANGED)
│   ├── step1_load_dataset.py        Dataset download (Na0s/Primock_med)
│   ├── step2_decode_audio.py        16 kHz decode
│   ├── step3_load_whisper.py        Whisper model + processor
│   ├── step4_attach_lora.py         LoRA adapter attachment
│   ├── step5_preprocess.py          Log-Mel + tokenisation
│   ├── step6_training_config.py     Training args + data collator + WER metric
│   └── main.py                      Steps 1-6 orchestrator
│
├── whisperFineTuning/               ← Team B code (UNCHANGED)
│   ├── train.py                     Steps 7-10 training loop
│   ├── config.py                    Dynamic config factory
│   ├── step7_forward_pass.py        Inference-only forward pass (reference)
│   ├── step8_compute_loss.py        Loss computation (reference)
│   ├── step9_backprop.py            Backprop (reference)
│   └── step10_validation.py        Validation helpers (reference)
│
├── api/                             ← NEW (your part)
│   └── intake_api.py               FastAPI: /transcribe + /ground-truth
│
├── error_bank/                      ← NEW (your part)
│   └── error_bank.py               Error logging + medical term bank
│
├── validation/                      ← NEW (your part)
│   ├── run_validation.py            Offline test-split evaluation
│   └── report_*.json               Generated reports
│
├── data/
│   ├── incoming/                    Saved audio files from API
│   └── transcript_store.json        Phase-1/2 pairing store
│
├── checkpoints/
│   ├── best/                        Best LoRA checkpoint
│   └── latest/                      Latest checkpoint (for resume)
│
├── medical_error_bank.json          Grows with every ground truth submission
├── run_pipeline.py                  ← NEW master entry point
├── requirements.txt
└── README.md
```

---

## How the two-phase flow works

```
PHASE 1 (immediate)
  Team 2 → POST /transcribe  (audio file)
         ← { sample_id, transcript, corrected_transcript }

PHASE 2 (async — when clinician is done reviewing)
  Team 2 → POST /ground-truth  (sample_id + verified text)
         ← { wer, bank_summary, top_5_errors }
         → error_bank.py logs errors, updates medical_error_bank.json
         → correction_map grows for next predictions
```

The `sample_id` returned in Phase 1 is the key that links both phases.
The ground truth never needs to arrive with the audio.

---

## Quick start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run full training pipeline + validation
```bash
python run_pipeline.py
```

### 3. Skip training, start API with existing checkpoint
```bash
python run_pipeline.py --skip-train --checkpoint ./checkpoints/best --serve
```

### 4. Start API only
```bash
uvicorn api.intake_api:app --reload --port 8000
```

### 5. Run validation only (test split)
```bash
python -m validation.run_validation --checkpoint ./checkpoints/best
# Quick run (first 10 samples):
python -m validation.run_validation --samples 10
```

---

## API endpoints

| Method | Endpoint              | Description                          |
|--------|-----------------------|--------------------------------------|
| POST   | `/transcribe`         | Phase 1: audio → transcript          |
| POST   | `/ground-truth`       | Phase 2: pair verified text          |
| GET    | `/status/{sample_id}` | Check a sample's status              |
| GET    | `/bank/summary`       | Medical term bank stats              |
| GET    | `/bank/top-errors`    | Most frequently wrong terms          |
| GET    | `/health`             | Liveness check                       |
| GET    | `/docs`               | Interactive Swagger UI               |

### Example cURL calls

```bash
# Phase 1 — send audio
curl -X POST http://localhost:8000/transcribe \
  -F "audio=@/path/to/recording.wav"

# Returns: {"sample_id": "abc-123", "transcript": "...", ...}

# Phase 2 — send ground truth later
curl -X POST http://localhost:8000/ground-truth \
  -F "sample_id=abc-123" \
  -F "ground_truth=Patient was prescribed metformin 500mg twice daily"

# Check term bank
curl http://localhost:8000/bank/top-errors?n=10
```

---

## What grows over time

`medical_error_bank.json` accumulates every error across all ground truth submissions.
Each call to `POST /ground-truth` adds:
- New word-level error entries (substitute / delete / insert)
- Updated term frequency counts (correct hits + error hits)
- Automatic correction_map entries for substitution errors

The `/transcribe` endpoint reads this map on every call, so predictions
improve passively as more ground truths are submitted — no retraining needed
for known terminology fixes.

---

## Running pipeline steps individually

Each existing step file can still be run standalone:
```bash
cd med_scribe
python med_lora/step1_load_dataset.py
python med_lora/step2_decode_audio.py
# ... etc
```

The new files can also run standalone:
```bash
python -m validation.run_validation --samples 5
uvicorn api.intake_api:app --reload
```
