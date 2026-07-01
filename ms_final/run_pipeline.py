"""
run_pipeline.py
================
Master entry point for the full med scribe training pipeline.

Connects the two existing codebases without modifying either:
  med_lora/          → steps 1-6  (dataset, decode, whisper, lora, preprocess, config)
  whisperFineTuning/ → steps 7-10 (training loop, validation, checkpointing)

Then optionally starts the API server for live inference.

Usage:
    # Full training pipeline
    python run_pipeline.py

    # Training + start API after
    python run_pipeline.py --serve

    # Skip training, just run validation on test set
    python run_pipeline.py --skip-train --checkpoint ./checkpoints/best

    # Skip training, just start API
    python run_pipeline.py --skip-train --serve

Dataset: Na0s/Primock_med (loaded via existing step1_load_dataset.py)
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from pathlib import Path
from dataclasses import asdict

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "med_lora"))
sys.path.insert(0, str(ROOT / "whisperFineTuning"))
sys.path.insert(0, str(ROOT / "error_bank"))
sys.path.insert(0, str(ROOT / "validation"))

# ── Existing med_lora steps (imported unchanged) ────────────────────────────
from step1_load_dataset  import load_primock_med
from step2_decode_audio  import decode_dataset
from step3_load_whisper  import load_whisper, run_sanity_check, print_deliverable
from step4_attach_lora   import attach_lora
from step5_preprocess    import preprocess_dataset
from step6_training_config import build_training_components

# ── Existing whisperFineTuning train loop (imported unchanged) ──────────────
from train import train

# ── Our new modules ──────────────────────────────────────────────────────────
from error_bank import get_summary


# ---------------------------------------------------------------------------
# Helpers to adapt med_lora output → train() input format
# ---------------------------------------------------------------------------

def hf_dataset_to_list(hf_dataset) -> list[dict]:
    """
    Convert a HuggingFace Dataset (preprocessed) into the list[dict] format
    that whisperFineTuning/train.py expects.

    train.py expects each dict to have:
        input_features : torch.Tensor  shape (80, 3000)
        labels         : torch.Tensor  1D int64, pad=-100
        raw_text       : str           original transcript (for WER in step 10)
    """
    samples = []
    for row in hf_dataset:
        feat = row["input_features"]
        if not isinstance(feat, torch.Tensor):
            feat = torch.tensor(feat, dtype=torch.float32)
        if feat.ndim == 3:        # (1, 80, 3000) → (80, 3000)
            feat = feat.squeeze(0)

        lbl = row["labels"]
        if not isinstance(lbl, torch.Tensor):
            lbl = torch.tensor(lbl, dtype=torch.long)

        samples.append({
            "input_features": feat,
            "labels"        : lbl,
            "raw_text"      : row.get("sentence", ""),   # needed by train.py for WER
        })
    return samples


def build_train_config(training_config, output_dir: str) -> dict:
    """
    Convert MedicalWhisperTrainingConfig (from step6) into the plain dict
    that whisperFineTuning/train.py expects.

    We map the fields that train.py reads. Any key train.py doesn't use
    is harmless — it uses config.get() with defaults.
    """
    cfg = dict(training_config) if isinstance(training_config, dict) else asdict(training_config)

    # train.py needs max_steps; if not set, derive from epochs × steps-per-epoch
    if cfg.get("max_steps", -1) == -1:
        # Will be filled in after we know dataset size (see main below)
        cfg["max_steps"] = None

    # train.py config keys (mapped from step6 names)
    cfg.setdefault("warmup_steps",                50)
    cfg.setdefault("adam_beta1",                  0.9)
    cfg.setdefault("adam_beta2",                  0.999)
    cfg.setdefault("max_grad_norm",               1.0)
    cfg.setdefault("fp16",                        False)
    cfg.setdefault("bf16",                        False)
    cfg.setdefault("early_stopping_patience",     5)
    cfg.setdefault("num_workers",                 0)     # 0 = safe on all OS
    cfg.setdefault("eval_steps",                  50)   # evaluate every 50 steps
    cfg.setdefault("logging_steps",               10)
    cfg["output_dir"] = output_dir

    return cfg


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main(args):
    print("\n" + "=" * 65)
    print("MED SCRIBE — FULL PIPELINE")
    print("=" * 65)

    OUTPUT_DIR = str(ROOT / "checkpoints")

    if not args.skip_train:
        # ── STEP 1: Load dataset ──────────────────────────────────────────────
        dataset = load_primock_med()

        # ── STEP 2: Decode audio ──────────────────────────────────────────────
        dataset, first_sample, first_arr = decode_dataset(dataset)

        # ── STEP 3: Load Whisper ──────────────────────────────────────────────
        processor, model = load_whisper()
        run_sanity_check(model, processor, first_arr, first_sample)
        print_deliverable()

        # ── STEP 4: Attach LoRA ───────────────────────────────────────────────
        print("\n-- Step 4: Attaching LoRA adapters --")
        lora_model = attach_lora(model)

        # ── STEP 5: Preprocess ────────────────────────────────────────────────
        processed_dataset = preprocess_dataset(dataset, processor)

        # ── STEP 6: Build training config ─────────────────────────────────────
        training_args, data_collator, compute_metrics, training_config = (
            build_training_components(
                processor       = processor,
                lora_model      = lora_model,
                output_dir      = OUTPUT_DIR,
                save_config_path= str(ROOT / "training_config_active.json"),
            )
        )

        # ── Adapt for train.py ────────────────────────────────────────────────
        train_list = hf_dataset_to_list(processed_dataset["train"])
        val_list   = hf_dataset_to_list(processed_dataset["validation"])

        train_cfg = build_train_config(training_config, OUTPUT_DIR)

        # Compute max_steps if not set
        if train_cfg.get("max_steps", -1) in (None, -1):
            steps_per_epoch = max(1, len(train_list) // train_cfg.get('per_device_train_batch_size', 2))
            train_cfg["max_steps"] = steps_per_epoch * train_cfg.get('num_train_epochs', 20)
            print(f"\n[pipeline] max_steps computed: {train_cfg['max_steps']} "
                  f"({steps_per_epoch} steps/epoch × {train_cfg.get('num_train_epochs', 20)} epochs)")

        print(f"\n[pipeline] Train samples : {len(train_list)}")
        print(f"[pipeline] Val   samples : {len(val_list)}")
        print(f"[pipeline] Max steps     : {train_cfg['max_steps']}")

        # ── STEPS 7–10: Training loop (existing train.py, unchanged) ──────────
        print("\n" + "=" * 65)
        print("STARTING TRAINING (steps 7-10 via whisperFineTuning/train.py)")
        print("=" * 65)

        summary = train(
            model      = lora_model,
            processor  = processor,
            train_data = train_list,
            val_data   = val_list,
            config     = train_cfg,
        )

        print("\n[pipeline] Training complete.")
        print(f"  Best step : {summary.get('best_step', 0)}")
        print(f"  Best WER  : {summary.get('best_wer', 999):.4f}")
        print(f"  Checkpoint: {summary.get('output_dir', './checkpoints')}/best")

        checkpoint_dir = str(Path(OUTPUT_DIR) / "best")

    else:
        checkpoint_dir = args.checkpoint
        print(f"[pipeline] Skipping training. Checkpoint: {checkpoint_dir}")

    # ── Validation on test split ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("RUNNING VALIDATION ON TEST SPLIT")
    print("=" * 65)

    from validation.run_validation import run_evaluation as run_validation
    run_validation(
        checkpoint_dir = checkpoint_dir,
        max_samples    = args.val_samples,
    )

    # ── Start API server ──────────────────────────────────────────────────────
    if args.serve:
        print("\n[pipeline] Starting API server on http://0.0.0.0:8000")
        print("  POST /transcribe     — Team 2 sends audio")
        print("  POST /ground-truth   — Clinician sends verified text")
        print("  GET  /bank/top-errors — Medical term bank")
        print("  GET  /docs           — Interactive API docs\n")
        import uvicorn
        uvicorn.run("api.intake_api:app", host="0.0.0.0", port=8000, reload=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Med Scribe full pipeline")
    parser.add_argument("--skip-train",  action="store_true",
                        help="Skip training, go straight to validation + serve")
    parser.add_argument("--checkpoint",  type=str, default=None,
                        help="Path to LoRA checkpoint (used when --skip-train)")
    parser.add_argument("--serve",       action="store_true",
                        help="Start FastAPI server after pipeline completes")
    parser.add_argument("--val-samples", type=int, default=None,
                        help="Limit validation to N samples (default: all)")
    args = parser.parse_args()

    if args.skip_train and args.checkpoint is None:
        args.checkpoint = str(ROOT / "checkpoints" / "best")

    main(args)
