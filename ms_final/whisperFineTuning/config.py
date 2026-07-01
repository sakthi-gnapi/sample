"""
config.py

Dynamic configuration factory for fine-tuning Whisper models with PEFT/LoRA.

Usage:
    from config import get_config, list_supported_models

    cfg = get_config()                                  # defaults to whisper-base
    cfg = get_config("openai/whisper-large-v3")          # tuned large-v3 config
    cfg = get_config("openai/whisper-small", lr=2e-4)    # override any field
"""

from dataclasses import dataclass, field, asdict, replace
from difflib import get_close_matches
from typing import List, Optional
import copy


# --------------------------------------------------------------------------- #
# Config schema
# --------------------------------------------------------------------------- #

@dataclass
class TrainingConfig:
    # --- model identity ---
    model_name: str = "openai/whisper-base"
    language: str = "en"
    task: str = "transcribe"

    # --- data ---
    train_dataset_path: str = "./data/train"
    eval_dataset_path: str = "./data/eval"
    sampling_rate: int = 16000

    # --- training hyperparams (model-size dependent) ---
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-3
    num_train_epochs: int = 3
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    lr_scheduler_type: str = "linear"

    # --- precision / memory ---
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = False

    # --- LoRA / PEFT config (model-size dependent) ---
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    lora_bias: str = "none"
    lora_task_type: str = "SEQ_2_SEQ_LM"

    # --- generation / eval ---
    predict_with_generate: bool = True
    generation_max_length: int = 225
    eval_strategy: str = "steps"
    eval_steps: int = 500
    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 3
    logging_steps: int = 25
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "wer"
    greater_is_better: bool = False

    # --- output ---
    output_dir: str = "./checkpoints/whisper-base-lora"
    run_name: str = "whisper-base-lora"
    report_to: str = "none"
    seed: int = 42

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- #
# Shared defaults across every model size
# --------------------------------------------------------------------------- #

BASE_CONFIG = {
    "task": "transcribe",
    "language": "en",
    "train_dataset_path": "./data/train",
    "eval_dataset_path": "./data/eval",
    "sampling_rate": 16000,
    "num_train_epochs": 3,
    "warmup_ratio": 0.05,
    "weight_decay": 0.0,
    "lr_scheduler_type": "linear",
    "predict_with_generate": True,
    "generation_max_length": 225,
    "eval_strategy": "steps",
    "eval_steps": 500,
    "save_strategy": "steps",
    "save_steps": 500,
    "save_total_limit": 3,
    "logging_steps": 25,
    "load_best_model_at_end": True,
    "metric_for_best_model": "wer",
    "greater_is_better": False,
    "lora_target_modules": ["q_proj", "v_proj"],
    "lora_bias": "none",
    "lora_task_type": "SEQ_2_SEQ_LM",
    "report_to": "none",
    "seed": 42,
}


# --------------------------------------------------------------------------- #
# Per-model tuned overrides (LoRA fine-tuning specific)
# --------------------------------------------------------------------------- #

MODEL_CONFIGS = {
    "openai/whisper-tiny": {
        "per_device_train_batch_size": 32,
        "per_device_eval_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "learning_rate": 1e-3,
        "fp16": True,
        "bf16": False,
        "gradient_checkpointing": False,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
    },
    "openai/whisper-base": {
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 1e-3,
        "fp16": True,
        "bf16": False,
        "gradient_checkpointing": False,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
    },
    "openai/whisper-small": {
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-4,
        "fp16": True,
        "bf16": False,
        "gradient_checkpointing": False,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
    "openai/whisper-medium": {
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1e-4,
        "fp16": False,
        "bf16": True,
        "gradient_checkpointing": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
    "openai/whisper-large-v2": {
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "learning_rate": 1e-5,
        "fp16": False,
        "bf16": True,
        "gradient_checkpointing": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
    },
    "openai/whisper-large-v3": {
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "learning_rate": 1e-5,
        "fp16": False,
        "bf16": True,
        "gradient_checkpointing": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
    },
    "openai/whisper-large-v3-turbo": {
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-5,
        "fp16": False,
        "bf16": True,
        "gradient_checkpointing": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
}

DEFAULT_MODEL = "openai/whisper-base"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def list_supported_models() -> List[str]:
    """Return all model names that have a tuned config."""
    return sorted(MODEL_CONFIGS.keys())


def _resolve_model_name(model_name: str) -> str:
    """
    Validate model_name against the registry. Allows short aliases
    like 'large-v3' or 'base' in addition to full 'openai/whisper-*' names.
    Raises a clear error with a close-match suggestion on typos.
    """
    if model_name in MODEL_CONFIGS:
        return model_name

    # try alias match, e.g. "large-v3" -> "openai/whisper-large-v3"
    alias = f"openai/whisper-{model_name}"
    if alias in MODEL_CONFIGS:
        return alias

    candidates = list(MODEL_CONFIGS.keys()) + [
        k.replace("openai/whisper-", "") for k in MODEL_CONFIGS.keys()
    ]
    close = get_close_matches(model_name, candidates, n=1)
    suggestion = f" Did you mean '{close[0]}'?" if close else ""

    raise ValueError(
        f"Unsupported model '{model_name}'.{suggestion}\n"
        f"Supported models: {list_supported_models()}"
    )


def _derive_output_dir(model_name: str) -> str:
    short = model_name.replace("openai/whisper-", "")
    return f"./checkpoints/whisper-{short}-lora"


def _derive_run_name(model_name: str) -> str:
    short = model_name.replace("openai/whisper-", "")
    return f"whisper-{short}-lora"


# --------------------------------------------------------------------------- #
# Main factory
# --------------------------------------------------------------------------- #

def get_config(model_name: str = DEFAULT_MODEL, **overrides) -> TrainingConfig:
    """
    Build a TrainingConfig dynamically based on the model to be fine-tuned.

    Merge order (later wins):
        1. BASE_CONFIG          (shared across all models)
        2. MODEL_CONFIGS[model] (tuned per model size)
        3. explicit overrides   (caller kwargs)

    Args:
        model_name: full HF model id (e.g. "openai/whisper-large-v3")
                    or short alias (e.g. "large-v3", "base").
        **overrides: any TrainingConfig field to force-override
                     (e.g. learning_rate=2e-4, num_train_epochs=5).

    Returns:
        TrainingConfig instance ready to drive Seq2SeqTrainingArguments,
        LoraConfig, processor, etc.
    """
    resolved_name = _resolve_model_name(model_name)

    merged = copy.deepcopy(BASE_CONFIG)
    merged.update(copy.deepcopy(MODEL_CONFIGS[resolved_name]))

    merged["model_name"] = resolved_name
    merged["output_dir"] = _derive_output_dir(resolved_name)
    merged["run_name"] = _derive_run_name(resolved_name)

    # explicit caller overrides win over everything
    merged.update(overrides)

    # build dataclass, ignoring any unknown stray keys defensively
    valid_fields = {f for f in TrainingConfig.__dataclass_fields__}
    filtered = {k: v for k, v in merged.items() if k in valid_fields}

    return TrainingConfig(**filtered)


if __name__ == "__main__":
    # quick smoke test / demo
    print("Supported models:", list_supported_models())
    print()

    default_cfg = get_config()
    print("Default config (whisper-base):")
    print(default_cfg)
    print()

    large_cfg = get_config("openai/whisper-large-v3")
    print("Large-v3 config:")
    print(large_cfg)
    print()

    alias_cfg = get_config("small", learning_rate=3e-4)
    print("Alias 'small' + override learning_rate:")
    print(alias_cfg)