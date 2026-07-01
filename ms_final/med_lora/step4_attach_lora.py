"""
Step 4: Attach LoRA adapters
==============================
Freezes base Whisper weights and attaches LoRA to attention + FFN projections.

Design decisions:
  - NO task_type in LoraConfig — prevents PEFT from injecting input_ids into
    WhisperForConditionalGeneration.forward(), which only accepts input_features.
    This is the fix for: TypeError: got unexpected keyword argument 'input_ids'
  - NO prepare_model_for_kbit_training — that function is only needed when the
    base model is loaded in 4-bit/8-bit. We load in full precision (step3).
  - target_modules includes q/k/v/out (attention routing) + fc1/fc2 (FFN).
    Medical terms are out-of-distribution for base Whisper — attention-only
    LoRA can't relearn vocabulary, FFN LoRA can.
  - r=16, alpha=32, dropout=0.1 — conservative rank for 322-sample dataset
    to avoid overfitting.
"""

from typing import List, Optional
from peft import LoraConfig, get_peft_model


def attach_lora(
    model,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    target_modules: Optional[List[str]] = None,
):
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        # NO task_type — prevents PEFT injecting input_ids into Whisper forward()
    )

    model = get_peft_model(model, lora_config)

    trainable, total = 0, 0
    for _, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()

    pct = 100 * trainable / total
    print(f"[LoRA] Trainable params: {trainable:,}  ({pct:.3f}% of {total:,} total)")
    print(f"[LoRA] Target modules  : {target_modules}")
    return model


if __name__ == "__main__":
    from step3_load_whisper import load_whisper
    _, model = load_whisper()
    print("\n-- Step 4: Attaching LoRA adapters --")
    lora_model = attach_lora(model)
    print("LoRA attachment complete.")
