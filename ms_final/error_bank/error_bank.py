"""
error_bank.py
=============
Logs transcription errors from (prediction, ground_truth) pairs
and maintains a growing medical term bank.

Nothing in this file modifies med_lora or whisperFineTuning code.
It is called AFTER the model produces a transcript and AFTER
ground truth arrives via the /ground-truth API endpoint.

Structure of medical_error_bank.json
-------------------------------------
{
  "errors": [
    {
      "audio_id"       : "uuid-...",
      "timestamp"      : "2026-06-29T10:00:00Z",
      "error_type"     : "substitute" | "delete" | "insert",
      "reference_word" : "metformin",    # what it should have been
      "predicted_word" : "met forming",  # what the model said
      "context"        : "...surrounding words..."
    },
    ...
  ],
  "term_freq": {
    "metformin": {"errors": 5, "correct": 12},
    ...
  },
  "correction_map": {
    "met forming": "metformin",
    ...
  },
  "summary": {
    "total_pairs"  : 42,
    "total_errors" : 87,
    "overall_wer"  : 0.143
  }
}
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict

import jiwer

BANK_FILE = Path(__file__).parent / "medical_error_bank.json"


# ---------------------------------------------------------------------------
# Load / Save
# ---------------------------------------------------------------------------

def load_bank() -> dict:
    if BANK_FILE.exists():
        return json.loads(BANK_FILE.read_text())
    return {
        "errors": [],
        "term_freq": {},
        "correction_map": {},
        "summary": {"total_pairs": 0, "total_errors": 0, "overall_wer": 0.0},
    }


def save_bank(bank: dict) -> None:
    BANK_FILE.write_text(json.dumps(bank, indent=2))


# ---------------------------------------------------------------------------
# Core logging
# ---------------------------------------------------------------------------

def _get_context(words: list[str], idx: int, window: int = 3) -> str:
    start = max(0, idx - window)
    end   = min(len(words), idx + window + 1)
    ctx   = words[start:end]
    return " ".join(ctx)


def log_errors(predicted: str, reference: str, audio_id: str) -> dict:
    """
    Compare predicted transcript against reference (ground truth).
    Logs all word-level errors into the bank and updates term frequencies.

    Returns the updated bank dict.
    """
    bank = load_bank()

    # Normalise — lowercase, strip punctuation edges
    pred_clean = predicted.strip().lower()
    ref_clean  = reference.strip().lower()

    # WER for this sample
    try:
        sample_wer = jiwer.wer(ref_clean, pred_clean)
    except Exception:
        sample_wer = 1.0

    # Word-level alignment
    try:
        ops_result = jiwer.process_words(ref_clean, pred_clean)
        alignments = ops_result.alignments[0] if ops_result.alignments else []
    except Exception:
        alignments = []

    ref_words  = ref_clean.split()
    pred_words = pred_clean.split()
    timestamp  = datetime.now(timezone.utc).isoformat()
    new_errors = 0

    for op in alignments:
        etype = op.type
        if etype == "equal":
            # Track correct hits for context
            for i in range(op.ref_start_idx, op.ref_end_idx):
                word = ref_words[i] if i < len(ref_words) else None
                if word:
                    if word not in bank["term_freq"]:
                        bank["term_freq"][word] = {"errors": 0, "correct": 0}
                    bank["term_freq"][word]["correct"] += 1
            continue

        ref_word  = " ".join(ref_words[op.ref_start_idx:op.ref_end_idx])  if etype != "insert"     else None
        pred_word = " ".join(pred_words[op.hyp_start_idx:op.hyp_end_idx]) if etype != "delete"     else None
        context   = _get_context(ref_words, op.ref_start_idx)

        entry = {
            "audio_id"      : audio_id,
            "timestamp"     : timestamp,
            "error_type"    : etype,
            "reference_word": ref_word,
            "predicted_word": pred_word,
            "context"       : context,
        }
        bank["errors"].append(entry)
        new_errors += 1

        # Update term freq for the reference word
        if ref_word:
            if ref_word not in bank["term_freq"]:
                bank["term_freq"][ref_word] = {"errors": 0, "correct": 0}
            bank["term_freq"][ref_word]["errors"] += 1

        # Build/update correction map for substitutions
        if etype == "substitute" and pred_word and ref_word:
            existing = bank["correction_map"].get(pred_word)
            # Only add if not already mapped, or if this error is more frequent
            if existing is None:
                bank["correction_map"][pred_word] = ref_word
            # If it maps somewhere else, keep whichever ref is more common
            # (simple heuristic — most frequent ref wins)

    # Update summary
    s = bank["summary"]
    s["total_pairs"]  += 1
    s["total_errors"] += new_errors
    # Rolling average WER
    n = s["total_pairs"]
    s["overall_wer"] = round(
        ((s["overall_wer"] * (n - 1)) + sample_wer) / n, 4
    )

    save_bank(bank)
    return bank


# ---------------------------------------------------------------------------
# Clinical correction layer
# ---------------------------------------------------------------------------

def correct_transcript(text: str) -> tuple[str, list[dict]]:
    """
    Apply the correction_map from the medical term bank to fix
    known transcription errors in a new prediction.

    Returns:
        corrected_text : str   — text with known errors fixed
        applied        : list  — list of corrections that were applied
    """
    bank = load_bank()
    correction_map = bank.get("correction_map", {})

    if not correction_map:
        return text, []

    words   = text.split()
    applied = []
    result  = []

    i = 0
    while i < len(words):
        matched = False
        # Try multi-word matches first (up to 4 words)
        for length in range(4, 0, -1):
            phrase = " ".join(words[i:i+length]).lower()
            if phrase in correction_map:
                correction = correction_map[phrase]
                applied.append({"original": phrase, "corrected": correction})
                result.append(correction)
                i += length
                matched = True
                break
        if not matched:
            result.append(words[i])
            i += 1

    return " ".join(result), applied


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def get_top_errors(n: int = 20) -> list[tuple[str, int]]:
    """Return the N most frequently misrecognised medical terms."""
    bank = load_bank()
    freq = bank.get("term_freq", {})
    ranked = sorted(freq.items(), key=lambda x: -x[1].get("errors", 0))
    return [(word, info["errors"]) for word, info in ranked[:n] if info["errors"] > 0]


def get_summary() -> dict:
    return load_bank().get("summary", {})
