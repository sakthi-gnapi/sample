"""
whisperFineTuning/train.py  —  Steps 7-10 unified training loop

Key design decisions:
  - Forward pass uses model.get_base_model()() — bypasses PeftModel.forward()
    which injects input_ids and conflicts with Whisper's input_features kwarg.
    LoRA weights are already injected into base model attention layers via
    PEFT hooks — gradients flow correctly through get_base_model().
  - generate() uses model.generate() directly — PEFT routes this correctly
    in all versions. language/task forced explicitly per utterance to prevent
    Whisper auto-detecting the wrong language during medical fine-tune.
  - GradScaler instantiated with enabled=bool only — PyTorch 2.x removed the
    positional device argument.
  - num_workers=0 — safe on Windows (spawn restriction) and Kaggle kernels.
  - WER normalisation applied to both ref and pred before scoring — this was
    the root cause of WER > 1.0 (comparing mixed-case + punctuation strings).
  - fp16 used only when CUDA is available — prevents crash on CPU (Windows).
"""

import os, json, re, time
import torch
import numpy as np
from contextlib import nullcontext
from dataclasses import dataclass
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
from transformers import WhisperProcessor, get_linear_schedule_with_warmup
from jiwer import wer as compute_wer


def normalise(text: str) -> str:
    """Lowercase + strip punctuation for fair WER comparison."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class PreprocessedDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]


def collate_fn(batch, pad_token_id):
    features  = torch.stack([b["input_features"] for b in batch])
    raw_texts = [b["raw_text"] for b in batch]
    max_len   = max(b["labels"].size(0) for b in batch)
    padded    = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        padded[i, :b["labels"].size(0)] = b["labels"]
    return {"input_features": features, "labels": padded, "raw_texts": raw_texts}


@dataclass
class EarlyStoppingState:
    patience    : int   = 5
    min_delta   : float = 1e-4
    best_wer    : float = float("inf")
    counter     : int   = 0
    should_stop : bool  = False
    best_step   : int   = 0

    def step(self, wer, step_num):
        if wer < (self.best_wer - self.min_delta):
            self.best_wer  = wer
            self.counter   = 0
            self.best_step = step_num
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(model, step, metrics, save_dir, tag):
    path = os.path.join(save_dir, tag)
    os.makedirs(path, exist_ok=True)
    # PeftModel.save_pretrained saves ADAPTER ONLY — base Whisper not re-saved
    model.save_pretrained(path)
    with open(os.path.join(path, "metadata.json"), "w") as f:
        json.dump({"step": step, **metrics}, f, indent=2)
    print(f"[ckpt] Saved {tag} | step {step} | WER {metrics.get('val_wer', 0):.4f}")


def run_validation(model, val_loader, processor, device, use_amp, amp_dtype):
    """
    Compute validation loss and WER.

    Forward: model.get_base_model()() — bypasses PeftModel.forward() input_ids
    collision. generate: model.generate() — PEFT routes correctly.
    Both ref and pred normalised before WER — prevents 900%+ WER from
    punctuation/case mismatch.
    """
    model.eval()
    base   = model.get_base_model()
    losses, preds, refs = [], [], []

    with torch.no_grad():
        for batch in val_loader:
            features  = batch["input_features"].to(device)
            labels    = batch["labels"].to(device)
            raw_texts = batch["raw_texts"]

            ctx = (
                autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)
                if use_amp else nullcontext()
            )
            with ctx:
                out = base(input_features=features, labels=labels, return_dict=True)
            losses.append(out.loss.item())

            # Force language + task — prevents Whisper auto-detecting language
            # per utterance during medical-domain fine-tuning (causes hallucination)
            ids = model.generate(
                input_features=features,
                language="en",
                task="transcribe",
                max_new_tokens=225,
                num_beams=1,
                no_repeat_ngram_size=3,
            )
            decoded = processor.batch_decode(ids, skip_special_tokens=True)
            # Normalise both sides — critical for correct WER
            preds.extend([normalise(d) for d in decoded])
            refs.extend([normalise(t) for t in raw_texts])

    model.train()
    val_loss = float(np.mean(losses))
    val_wer  = compute_wer(refs, preds) if any(r.strip() for r in refs) else float("nan")
    return val_loss, val_wer


def train(model, processor, train_data, val_data, config) -> dict:
    """
    Steps 7-10: LoRA fine-tuning loop with validation.

    Returns dict: best_step, best_wer, total_steps, output_dir.
    """
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # fp16 only when CUDA available — crashes on CPU
    use_amp   = config.get("fp16", False) and torch.cuda.is_available()
    amp_dtype = torch.float16

    print(f"[train] device={device}  amp={use_amp}  dtype={amp_dtype}")

    # ── Contract checks ───────────────────────────────────────────────────────
    assert len(train_data) > 0 and len(val_data) > 0
    s = train_data[0]
    assert "input_features" in s, "Missing input_features"
    assert "labels"         in s, "Missing labels"
    assert "raw_text"       in s, "Missing raw_text"
    assert s["input_features"].shape == torch.Size([80, 3000]), (
        f"Expected mel (80,3000), got {s['input_features'].shape}"
    )

    # Hard contract: raw_text must NOT be empty — catches step5 column-drop bug
    non_empty = sum(1 for x in train_data if x["raw_text"].strip())
    assert non_empty == len(train_data), (
        f"{len(train_data) - non_empty} train samples have EMPTY raw_text — "
        "WER will be meaningless. Check step5_preprocess.py column drop logic."
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[contract] ✓ train_data: {len(train_data)} samples")
    print(f"[contract] ✓ val_data:   {len(val_data)} samples")
    print(f"[contract] ✓ mel shape:  {s['input_features'].shape}")
    print(f"[contract] ✓ trainable:  {trainable:,} / {total:,} ({trainable/total:.2%})")
    print(f"[contract] ✓ raw_text non-empty: {non_empty}/{len(train_data)}")

    # ── Move model ────────────────────────────────────────────────────────────
    model = model.to(device)

    # Clear forced_decoder_ids with recursion guard
    def _clear_gen_config(m, _seen=None):
        if _seen is None:
            _seen = set()
        if id(m) in _seen:
            return
        _seen.add(id(m))
        if hasattr(m, "generation_config") and m.generation_config is not None:
            m.generation_config.forced_decoder_ids = None
        b = getattr(m, "base_model", None)
        if b is not None and b is not m:
            _clear_gen_config(b, _seen)
        i = getattr(m, "model", None)
        if i is not None and i is not m:
            _clear_gen_config(i, _seen)

    _clear_gen_config(model)
    print("[train] ✓ forced_decoder_ids cleared")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    pad_id   = processor.tokenizer.pad_token_id
    collate  = lambda b: collate_fn(b, pad_id)
    bs_train = config["per_device_train_batch_size"]
    bs_val   = config["per_device_eval_batch_size"]

    train_loader = DataLoader(
        PreprocessedDataset(train_data),
        batch_size=bs_train, shuffle=True,
        num_workers=0,      # 0 = safe on Windows + Kaggle
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        PreprocessedDataset(val_data),
        batch_size=bs_val, shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )

    # ── Optimiser ─────────────────────────────────────────────────────────────
    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer   = AdamW(
        lora_params,
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.01),
        betas=(config.get("adam_beta1", 0.9), config.get("adam_beta2", 0.999)),
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config["warmup_steps"],
        num_training_steps=config["max_steps"],
    )

    # GradScaler: enabled= kwarg only — PyTorch 2.x removed positional device arg
    scaler = GradScaler(enabled=use_amp)

    # ── Loop config ───────────────────────────────────────────────────────────
    output_dir  = config.get("output_dir", "./checkpoints")
    accum_steps = config.get("gradient_accumulation_steps", 4)
    early_stop  = EarlyStoppingState(patience=config.get("early_stopping_patience", 8))
    eval_every  = config.get("eval_steps", 50)
    log_every   = config.get("logging_steps", 10)

    t0           = time.time()
    global_step  = 0
    batch_idx    = 0
    running_loss = 0.0
    grad_norm    = 0.0
    optimizer.zero_grad(set_to_none=True)
    model.train()
    base_model = model.get_base_model()

    print(
        f"\n[train] 0 → {config['max_steps']} steps | "
        f"effective batch={bs_train}×{accum_steps}={bs_train*accum_steps} | "
        f"eval every {eval_every} | lr={config['learning_rate']}\n"
    )

    while global_step < config["max_steps"]:
        for batch in train_loader:
            if global_step >= config["max_steps"]:
                break

            features = batch["input_features"].to(device)
            labels   = batch["labels"].to(device)

            ctx = (
                autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)
                if use_amp else nullcontext()
            )

            # Use get_base_model() for forward — bypasses PeftModel.forward()
            # which injects input_ids conflicting with Whisper's input_features
            with ctx:
                out = base_model(input_features=features, labels=labels, return_dict=True)

            loss          = out.loss
            running_loss += loss.item()
            batch_idx    += 1

            scaler.scale(loss / accum_steps).backward()

            if batch_idx % accum_steps == 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    lora_params, config.get("max_grad_norm", 1.0)
                ).item()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1

            if global_step % log_every == 0:
                elapsed   = time.time() - t0
                steps_sec = global_step / max(elapsed, 1e-6)
                remaining = (config["max_steps"] - global_step) / max(steps_sec, 1e-6)
                avg_loss  = running_loss / log_every
                running_loss = 0.0
                print(
                    f"step {global_step:>5}/{config['max_steps']} | "
                    f"loss {avg_loss:.4f} | gnorm {grad_norm:.3f} | "
                    f"lr {scheduler.get_last_lr()[0]:.2e} | "
                    f"{steps_sec:.2f} s/s | ETA {remaining/60:.1f} min"
                )

            if global_step % eval_every == 0:
                val_loss, val_wer = run_validation(
                    model, val_loader, processor, device, use_amp, amp_dtype
                )
                improved = early_stop.step(val_wer, global_step)
                status   = "✓ best" if improved else f"no improvement ({early_stop.counter}/{early_stop.patience})"
                print(f"\n[val] step {global_step} | loss {val_loss:.4f} | WER {val_wer:.4f} | {status}\n")

                metrics = {"val_loss": val_loss, "val_wer": val_wer}
                if improved:
                    save_checkpoint(model, global_step, metrics, output_dir, "best")
                save_checkpoint(model, global_step, metrics, output_dir, "latest")

                if early_stop.should_stop:
                    print(
                        f"[train] Early stopping at step {global_step}. "
                        f"Best WER {early_stop.best_wer:.4f} at step {early_stop.best_step}."
                    )
                    break

            model.train()
            base_model = model.get_base_model()

        if early_stop.should_stop:
            break

    summary = {
        "best_step"   : early_stop.best_step,
        "best_wer"    : early_stop.best_wer,
        "total_steps" : global_step,
        "output_dir"  : output_dir,
    }
    print(f"\n[train] Done. Best WER {early_stop.best_wer:.4f} at step {early_stop.best_step}.")
    return summary
