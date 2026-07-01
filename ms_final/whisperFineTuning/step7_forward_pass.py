def forward_pass(
    audio_features: torch.Tensor,
    model: PeftModel,
    processor: WhisperProcessor,
    device: str = "cuda",
) -> list[str]:
    """
    Inference-only forward pass.
    Used by Team C (Step 13) for production transcription of new audio.
    Training forward pass is handled inline in train.py.
    """
    model.eval()
    audio_features = audio_features.to(device)

    with torch.no_grad():
        predicted_ids = model.generate(
            input_features=audio_features,
            forced_decoder_ids=processor.get_decoder_prompt_ids(
                language="en",
                task="transcribe",
            ),
        )

    return processor.batch_decode(predicted_ids, skip_special_tokens=True)