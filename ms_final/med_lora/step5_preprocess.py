"""
Step 5: Preprocess the Dataset
================================
FIXED: previously dropped the 'sentence' column during preprocessing,
which made every WER computation downstream compare predictions against
an EMPTY STRING reference -> WER of 90-110 (9000-11000% error), completely
decoupled from real model quality. 'sentence' is now preserved through
preprocessing since train.py / validation need it for WER + medical metrics.
"""

from datasets import DatasetDict
from transformers import WhisperProcessor


class MedicalWhisperPreprocessor:
    TARGET_SR        = 16_000
    MAX_LABEL_TOKENS = 448

    def __init__(self, processor: WhisperProcessor,
                 audio_column: str = "audio_array",
                 transcript_column: str = "sentence"):
        self.processor         = processor
        self.audio_column      = audio_column
        self.transcript_column = transcript_column

    def _audio_to_features(self, batch):
        audio_arrays = [a if isinstance(a, list) else a["array"] for a in batch[self.audio_column]]
        inputs = self.processor.feature_extractor(
            audio_arrays, sampling_rate=self.TARGET_SR,
            return_tensors="pt", padding="max_length", truncation=True,
        )
        batch["input_features"] = inputs.input_features
        return batch

    def _tokenize_labels(self, batch):
        labels = self.processor.tokenizer(
            batch[self.transcript_column], max_length=self.MAX_LABEL_TOKENS,
            truncation=True, padding="max_length",
        ).input_ids
        pad_id = self.processor.tokenizer.pad_token_id
        batch["labels"] = [[(t if t != pad_id else -100) for t in seq] for seq in labels]
        return batch

    def __call__(self, dataset_dict: DatasetDict, batch_size: int = 8) -> DatasetDict:
        print("[Preprocess] Extracting log-Mel features ...")
        dataset_dict = dataset_dict.map(
            self._audio_to_features, batched=True,
            batch_size=batch_size, desc="Audio -> log-Mel"
        )

        print("[Preprocess] Tokenizing transcripts ...")
        dataset_dict = dataset_dict.map(
            self._tokenize_labels, batched=True,
            batch_size=batch_size, desc="Text -> tokens"
        )

        # *** THE FIX *** — keep ground-truth text, only drop truly raw columns
        keep = {"input_features", "labels", self.transcript_column}
        for split in dataset_dict:
            drop = [c for c in dataset_dict[split].column_names if c not in keep]
            dataset_dict[split] = dataset_dict[split].remove_columns(drop)

        print("[Preprocess] Done.")
        for split, ds in dataset_dict.items():
            print(f"  {split:12s}: {len(ds):,} examples  | columns: {ds.column_names}")
        return dataset_dict


def preprocess_dataset(dataset: DatasetDict, processor: WhisperProcessor,
                        skip_preprocessing: bool = False) -> DatasetDict:
    if skip_preprocessing:
        print("\n-- Step 5: Skipped (data already pre-processed) --")
        return dataset
    print("\n-- Step 5: Preprocessing dataset --")
    return MedicalWhisperPreprocessor(processor)(dataset)
