"""
Step 6: Training config — returns plain dict
=============================================
The custom train.py loop reads directly from this dict — no HF Trainer needed.

Design decisions:
  - fp16 auto-detected from CUDA availability — avoids crash on CPU (Windows).
  - num_workers=0 — safe on both Windows (spawn restriction) and Kaggle.
  - batch_size=4, grad_accum=4 — effective batch 16, fits T4 16GB without OOM
    for whisper-base full precision.
  - learning_rate=1e-4, warmup=100, 20 epochs — tuned for 322-sample dataset.
  - early_stopping_patience=8 — more patience than default; small val set (10)
    has high WER variance so need more steps before declaring no improvement.
"""

import json
import re
import torch
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List
from transformers import WhisperProcessor


@dataclass
class MedicalWhisperTrainingConfig:
    output_dir                  : str   = "./checkpoints"
    learning_rate               : float = 1e-4
    weight_decay                : float = 0.01
    warmup_steps                : int   = 100
    per_device_train_batch_size : int   = 4
    per_device_eval_batch_size  : int   = 4
    gradient_accumulation_steps : int   = 4
    # fp16 auto-detected — True only when CUDA is available
    fp16                        : bool  = field(default_factory=lambda: torch.cuda.is_available())
    bf16                        : bool  = False
    num_train_epochs            : int   = 20
    max_steps                   : int   = -1   # computed from epochs in run_pipeline
    eval_steps                  : int   = 50
    save_steps                  : int   = 50
    logging_steps               : int   = 10
    max_grad_norm               : float = 1.0
    early_stopping_patience     : int   = 8
    adam_beta1                  : float = 0.9
    adam_beta2                  : float = 0.999
    seed                        : int   = 42
    num_workers                 : int   = 0    # 0 = safe on Windows + Kaggle
    resume                      : bool  = False

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str = "training_config.json"):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        print(f"[Config] Saved to {path}")

    @classmethod
    def load(cls, path: str):
        with open(path) as f:
            return cls(**json.load(f))


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor              : WhisperProcessor
    decoder_start_token_id : int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def normalise_text(text: str) -> str:
    text = text.lower()
    text = text.replace("dr.", "doctor").replace("dr ", "doctor ")
    text = text.replace("mr.", "mister").replace("mr ", "mister ")
    text = text.replace("mrs.", "missus").replace("mrs ", "missus ")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_training_components(
    processor,
    lora_model,
    output_dir="./checkpoints",
    save_config_path="training_config_active.json",
):
    print("\n-- Step 6: Building training config --")
    config = MedicalWhisperTrainingConfig(output_dir=output_dir)
    config.save(save_config_path)

    cfg = config.to_dict()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=lora_model.config.decoder_start_token_id,
    )

    # Returns (None, data_collator, None, cfg) — train.py uses cfg dict directly
    return None, data_collator, None, cfg
