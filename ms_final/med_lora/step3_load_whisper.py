"""
Step 3: Load Whisper model + processor
========================================
Loads whisper-base (or any model_name) in full precision.

Design decisions:
  - NO 4-bit/8-bit quantization — BitsAndBytesConfig is unreliable on Kaggle
    without a specific bitsandbytes build and adds no benefit at 322 samples.
    Full fp16 on GPU is both faster and more stable for this dataset size.
  - Only generation_config is touched — never model.config.
    transformers >= 4.45 raises ValueError if forced_decoder_ids /
    suppress_tokens are set on model.config directly.
  - Device-aware sanity check — works on both CPU (Windows) and CUDA (Kaggle).
  - processor.tokenizer.set_prefix_tokens bakes language+task into the prefix
    so downstream generate() calls need no forced_decoder_ids at all.
"""

import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

MODEL_NAME = "openai/whisper-base"


def load_whisper(model_name: str = MODEL_NAME):
    print("\n" + "=" * 60)
    print("STEP 3: Loading Whisper model + processor")
    print("=" * 60)

    processor = WhisperProcessor.from_pretrained(model_name)
    # Bake language + task into tokenizer prefix once — avoids needing
    # forced_decoder_ids anywhere downstream
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe")
    print(f"\n  Processor loaded  ({model_name})")

    # Full-precision load — no quantization config needed
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    # Only touch generation_config — NOT model.config
    # transformers >= 4.45 raises ValueError if these are on model.config
    model.generation_config.forced_decoder_ids    = None
    model.generation_config.suppress_tokens       = []
    model.generation_config.begin_suppress_tokens = []

    total = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded  |  parameters: {total:,}")
    return processor, model


def run_sanity_check(model, processor, arr, sample):
    """
    Baseline transcript BEFORE LoRA is attached.
    Shows what raw frozen Whisper produces — the BEFORE point.
    Device-aware: works on CPU (Windows dev) and CUDA (Kaggle GPU).
    """
    print("\nSanity check: base Whisper on first training sample ...")
    device = next(model.parameters()).device
    feats  = processor(arr, sampling_rate=16_000, return_tensors="pt").input_features.to(device)

    with torch.no_grad():
        ids = model.generate(
            feats,
            max_new_tokens=128,
            num_beams=1,
            no_repeat_ngram_size=3,
        )

    baseline = processor.batch_decode(ids, skip_special_tokens=True)[0]
    print(f"\n  Base Whisper : {baseline[:200]}")
    print(f"  Ground truth : {sample['sentence'][:200]}")
    return baseline


def print_deliverable():
    print("\n" + "=" * 60)
    print("DELIVERABLE -- Member 1 complete")
    print("=" * 60)
    print(
        "\nHand-off to Member 2:\n"
        "  dataset   -> DatasetDict  train(322) / validation(10) / test(10)\n"
        "               audio_array  : float32 list at 16 kHz\n"
        "               sentence     : doctor-corrected ground truth (TARGET)\n"
        "  model     -> WhisperForConditionalGeneration (whisper-base, full precision)\n"
        "  processor -> WhisperProcessor\n"
    )


if __name__ == "__main__":
    from step1_load_dataset import load_primock_med
    from step2_decode_audio import decode_dataset
    dataset = load_primock_med()
    dataset, sample, arr = decode_dataset(dataset)
    processor, model = load_whisper()
    run_sanity_check(model, processor, arr, sample)
    print_deliverable()
