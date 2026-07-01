def compute_loss(
    model          : PeftModel,
    audio_features : torch.Tensor,
    labels         : torch.Tensor,
    pad_token_id   : int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reference implementation of Step 8.
    In practice this logic runs inline inside train.py's training loop.
    This file exists to show explicitly what HuggingFace does internally
    and can be used for debugging or standalone loss inspection.
    """
    model.train()

    if pad_token_id != -100:
        labels = labels.clone()
        labels[labels == pad_token_id] = -100

    outputs = model(
        input_features=audio_features,
        labels=labels,
        return_dict=True,
    )

    return outputs.loss, outputs.logits   # manual_loss removed — dead code