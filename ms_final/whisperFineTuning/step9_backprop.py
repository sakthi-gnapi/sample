# step9_backpropagation.py
# Step 9: Backpropagation — reference implementation.
# This file documents what happens inside train.py's training loop.
# It is NOT called during training — train.py handles backprop inline
# to correctly support GradScaler (fp16) and gradient accumulation.
#
# Use this file for:
#   - understanding the backprop flow
#   - standalone debugging outside the training loop
#   - Team C reference when inspecting gradient behaviour

import torch
from peft import PeftModel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import GradScaler


def backprop_step(
    loss          : torch.Tensor,
    model         : PeftModel,
    optimizer     : AdamW,
    scheduler     : LambdaLR,
    scaler        : GradScaler,
    accum_steps   : int   = 1,
    max_grad_norm : float = 1.0,
    batch_idx     : int   = 0,
) -> float:
    """
    Single backpropagation step matching exactly what train.py does inline.

    Supports:
        - fp16 via GradScaler (loss scaling to prevent underflow)
        - gradient accumulation (zero_grad only after accum_steps batches)
        - gradient clipping (before optimizer step)

    Args:
        loss          : Scalar loss tensor from forward pass.
                        Must NOT be pre-divided by accum_steps — done here.
        model         : PeftModel with LoRA on decoder attention.
        optimizer     : AdamW built with only LoRA params.
        scheduler     : Linear warmup + decay scheduler.
        scaler        : GradScaler — disabled automatically for bf16/fp32.
        accum_steps   : How many batches to accumulate before stepping.
        max_grad_norm : Gradient clipping threshold.
        batch_idx     : Current batch index — controls when to step.

    Returns:
        grad_norm : Global L2 norm before clipping. 0.0 if accumulation
                    step not reached yet.
    """

    grad_norm = 0.0

    # ── 1. Backward ──────────────────────────────────────────────────────────
    # scaler.scale() multiplies loss by the current scale factor before
    # backward so gradients don't underflow in fp16.
    # Dividing by accum_steps keeps gradient magnitude consistent regardless
    # of how many batches we accumulate — without this, effective LR grows
    # proportionally with accum_steps.
    # For bf16/fp32, scaler is disabled — equivalent to plain loss.backward().
    scaler.scale(loss / accum_steps).backward()

    # ── 2. Optimizer step (only every accum_steps batches) ───────────────────
    if (batch_idx + 1) % accum_steps == 0:

        # Unscale gradients before clipping.
        # Converts scaled gradients back to true scale so clip threshold
        # is meaningful. No-op when scaler is disabled (bf16/fp32).
        scaler.unscale_(optimizer)

        # Clip — returns norm BEFORE clipping for logging.
        # Gradient flow at this point:
        #   loss → decoder attention output
        #     → W_effective = W_frozen + B @ A * scale
        #       → W_frozen : requires_grad=False → no grad (STOP)
        #       → B (LoRA) : requires_grad=True  → grad ✓
        #       → A (LoRA) : requires_grad=True  → grad ✓
        grad_norm = torch.nn.utils.clip_grad_norm_(
            parameters=[p for p in model.parameters() if p.requires_grad],
            max_norm  = max_grad_norm,
            norm_type = 2.0,
        ).item()

        # scaler.step() calls optimizer.step() internally after checking
        # for inf/nan gradients (skips step if found, adjusts scale).
        scaler.step(optimizer)

        # Adjust scale factor for next iteration.
        # Scale increases if no inf/nan seen, decreases if they were.
        scaler.update()

        # Step scheduler after optimizer — advances LR one position.
        scheduler.step()

        # Zero gradients AFTER step — not before backward.
        # Zeroing before backward would prevent accumulation across batches.
        optimizer.zero_grad(set_to_none=True)

    return grad_norm