"""
main.py — Whisper Medical LoRA Pipeline
=========================================
Orchestrates all six steps in sequence:

  Step 1  step1_load_dataset.py    Download & load Primock_med
  Step 2  step2_decode_audio.py    Decode audio to 16 kHz float32 arrays
  Step 3  step3_load_whisper.py    Load Whisper model + processor; sanity check
  Step 4  step4_attach_lora.py     Attach LoRA adapters (< 2% trainable params)
  Step 5  step5_preprocess.py      Log-Mel features + tokenised labels
  Step 6  step6_training_config.py Training args / data collator / WER metric

Final handoff dict (ready for Member 3's Seq2SeqTrainer) is printed at the end.

Usage
-----
    python main.py

Optional env vars
-----------------
    WHISPER_MODEL      model name on HuggingFace  (default: openai/whisper-small)
    OUTPUT_DIR         checkpoint output directory (default: ./whisper-medical-lora)
    CONFIG_PATH        path to save training_config.json
    SKIP_PREPROCESS    set to "1" if dataset already has input_features + labels
"""

import os

from step1_load_dataset  import load_primock_med
from step2_decode_audio  import decode_dataset
from step3_load_whisper  import load_whisper, run_sanity_check, print_deliverable
from step4_attach_lora   import attach_lora
from step5_preprocess    import preprocess_dataset
from step6_training_config import build_training_components
from med_lora.step1_load_dataset import load_primock_med
from med_lora.step2_decode_audio import decode_audio

dataset = load_primock_med()
dataset = decode_audio(dataset)  
# ---------------------------------------------------------------------------
# Config (override via environment variables)
# ---------------------------------------------------------------------------
WHISPER_MODEL    = os.getenv("WHISPER_MODEL",   "openai/whisper-small")
OUTPUT_DIR       = os.getenv("OUTPUT_DIR",      "./whisper-medical-lora")
CONFIG_PATH      = os.getenv("CONFIG_PATH",     "training_config.json")
SKIP_PREPROCESS  = os.getenv("SKIP_PREPROCESS", "0") == "1"


def main():
    # ------------------------------------------------------------------
    # Step 1 — Load dataset
    # ------------------------------------------------------------------
    dataset = load_primock_med()

    # ------------------------------------------------------------------
    # Step 2 — Decode audio
    # ------------------------------------------------------------------
    dataset, sample, arr = decode_dataset(dataset)

    # ------------------------------------------------------------------
    # Step 3 — Load Whisper model + processor; sanity check
    # ------------------------------------------------------------------
    processor, model = load_whisper(model_name=WHISPER_MODEL)
    baseline = run_sanity_check(model, processor, arr, sample)
    print_deliverable()

    # ------------------------------------------------------------------
    # Step 4 — Attach LoRA adapters
    # ------------------------------------------------------------------
    print("\n-- Step 4: Attaching LoRA adapters --")
    lora_model = attach_lora(model)

    # ------------------------------------------------------------------
    # Step 5 — Preprocess dataset
    # ------------------------------------------------------------------
    processed_dataset = preprocess_dataset(
        dataset,
        processor,
        skip_preprocessing=SKIP_PREPROCESS,
    )

    # ------------------------------------------------------------------
    # Step 6 — Build training components
    # ------------------------------------------------------------------
    training_args, data_collator, compute_metrics, training_config = (
        build_training_components(
            processor=processor,
            lora_model=lora_model,
            output_dir=OUTPUT_DIR,
            save_config_path=CONFIG_PATH,
        )
    )

    # ------------------------------------------------------------------
    # Assemble handoff dict for Member 3
    # ------------------------------------------------------------------
    handoff = {
        "trainer_kwargs": {
            "model"          : lora_model,
            "args"           : training_args,
            "train_dataset"  : processed_dataset["train"],
            "eval_dataset"   : processed_dataset["validation"],
            "data_collator"  : data_collator,
            "compute_metrics": compute_metrics,
            "tokenizer"      : processor.feature_extractor,
        },
        "lora_model"        : lora_model,
        "processed_dataset" : processed_dataset,
        "training_config"   : training_config,
        "data_collator"     : data_collator,
        "compute_metrics"   : compute_metrics,
        "processor"         : processor,
    }

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ALL STEPS COMPLETE — Handoff ready for Member 3")
    print("=" * 60)
    print(f"  Handoff keys      : {list(handoff.keys())}")
    print(f"  Train examples    : {len(handoff['processed_dataset']['train'])}")
    print(f"  Val examples      : {len(handoff['processed_dataset']['validation'])}")
    print(f"  Test examples     : {len(handoff['processed_dataset']['test'])}")
    print(f"  Output dir        : {OUTPUT_DIR}")
    print(f"  Config saved to   : {CONFIG_PATH}")
    print("\n[main.py] Pipeline complete.\n")

    return handoff


if __name__ == "__main__":
    main()
