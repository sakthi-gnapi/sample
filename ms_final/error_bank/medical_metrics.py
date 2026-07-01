"""
medical_metrics.py — Step 12 custom clinical metrics
======================================================
No hardcoded drug list. A word counts as "medical" if it either:
  (a) matches a dosage/measurement pattern (500mg, 5ml, twice, daily...), or
  (b) already appears in the error bank's term_freq (grows with real usage).
"""

import re
import jiwer
from error_bank import load_bank

DOSAGE_PATTERN = re.compile(
    r"^\d+(\.\d+)?(mg|mcg|ml|g|units?|mmol|iu|tablets?|capsules?|times|daily|"
    r"twice|thrice|hourly|weekly)$"
)


def _is_medical_word(word: str, known_terms: set) -> bool:
    w = word.lower().strip(".,!?")
    return bool(DOSAGE_PATTERN.match(w)) or w in known_terms


def medical_wer(references: list, hypotheses: list) -> dict:
    bank = load_bank()
    known_terms = set(bank.get("term_freq", {}).keys())

    med_refs, med_hyps = [], []
    for ref, hyp in zip(references, hypotheses):
        ref_words = ref.lower().split()
        hyp_words = hyp.lower().split()
        med_ref_words = [w for w in ref_words if _is_medical_word(w, known_terms)]
        if not med_ref_words:
            continue
        med_refs.append(" ".join(med_ref_words))
        med_hyp_words = [w for w in hyp_words if _is_medical_word(w, known_terms)]
        med_hyps.append(" ".join(med_hyp_words) if med_hyp_words else " ")

    if not med_refs:
        return {"medical_wer": None, "n_medical_refs": 0}

    return {"medical_wer": round(jiwer.wer(med_refs, med_hyps), 4), "n_medical_refs": len(med_refs)}


def drug_recognition_accuracy(references: list, hypotheses: list) -> dict:
    bank = load_bank()
    known_terms = set(bank.get("term_freq", {}).keys())

    total, correct = 0, 0
    for ref, hyp in zip(references, hypotheses):
        hyp_words = set(w.lower().strip(".,!?") for w in hyp.split())
        for w in ref.lower().split():
            w = w.strip(".,!?")
            if _is_medical_word(w, known_terms):
                total += 1
                if w in hyp_words:
                    correct += 1

    if total == 0:
        return {"drug_recognition_accuracy": None, "n_drug_tokens": 0}
    return {"drug_recognition_accuracy": round(correct / total, 4),
            "n_drug_tokens": total, "n_correct": correct}
