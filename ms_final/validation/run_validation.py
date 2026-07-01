"""
validation/run_validation.py
==============================
FIXED: row["audio"]["array"] -> row["audio_array"]  (Audio(decode=False) means
"audio" is {bytes,path} only; the decoded 16kHz array lives in "audio_array",
added by step2_decode_audio.py — the old key never existed, hence KeyError).

ADDED: Medical WER, Drug Recognition Accuracy (Step 12), full BEFORE (baseline
Whisper) vs AFTER (LoRA fine-tuned) visual comparison table, error bank dump.
"""

import sys, argparse, json, re
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "med_lora"))
sys.path.insert(0, str(ROOT / "error_bank"))

import torch
import jiwer
from peft import PeftModel

from step1_load_dataset import load_primock_med
from step2_decode_audio  import decode_dataset
from step3_load_whisper  import load_whisper
from step4_attach_lora   import attach_lora

try:
    from error_bank import log_errors, correct_transcript, get_top_errors, get_summary
    from medical_metrics import medical_wer, drug_recognition_accuracy
    HAS_ERROR_BANK = True
except ImportError:
    HAS_ERROR_BANK = False
    def correct_transcript(t): return t, []
    def log_errors(**kw): pass
    def get_top_errors(n): return []
    def get_summary(): return {}
    def medical_wer(r, h): return {"medical_wer": None, "n_medical_refs": 0}
    def drug_recognition_accuracy(r, h): return {"drug_recognition_accuracy": None, "n_drug_tokens": 0}


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer(refs, hyps):
    try:
        return jiwer.wer([normalise(r) for r in refs], [normalise(h) for h in hyps])
    except Exception:
        return float("nan")


def extract_confused_pairs(references, hypotheses):
    confused = Counter()
    for ref, hyp in zip(references, hypotheses):
        ref_words = normalise(ref).split()
        hyp_words = normalise(hyp).split()
        min_len = min(len(ref_words), len(hyp_words))
        for i in range(min_len):
            if ref_words[i] != hyp_words[i]:
                confused[(ref_words[i], hyp_words[i])] += 1
        for w in ref_words[min_len:]:
            confused[(w, "<deleted>")] += 1
        for w in hyp_words[min_len:]:
            confused[("<inserted>", w)] += 1
    return confused


def correction_rate(baseline_hyps, lora_hyps, references):
    corrected, total_errors = 0, 0
    for ref, base, lora in zip(references, baseline_hyps, lora_hyps):
        ref_w  = normalise(ref).split()
        base_w = normalise(base).split()
        lora_w = normalise(lora).split()
        for i, rw in enumerate(ref_w):
            base_wrong = i >= len(base_w) or base_w[i] != rw
            if base_wrong:
                total_errors += 1
                if i < len(lora_w) and lora_w[i] == rw:
                    corrected += 1
    return (corrected / total_errors if total_errors > 0 else None, corrected, total_errors)


def load_base_model():
    processor, model = load_whisper()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return processor, model, device


def load_lora_on_base(base_model, checkpoint_dir):
    adapter_cfg = Path(checkpoint_dir) / "adapter_config.json"
    if not adapter_cfg.exists():
        print(f"  [warn] No adapter_config.json in {checkpoint_dir} — using fresh (untrained) LoRA")
        return attach_lora(base_model)
    return PeftModel.from_pretrained(base_model, checkpoint_dir)


def transcribe(audio_array, processor, model, device):
    feats = processor(audio_array, sampling_rate=16_000, return_tensors="pt").input_features.to(device)
    with torch.no_grad():
        # FIX: force language/task, don't rely on per-utterance auto-detect
        ids = model.generate(input_features=feats, language="en", task="transcribe", max_new_tokens=225, num_beams=1)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def hr(char="─", width=100): print(char * width)
def section(title):
    print("\n" + "═" * 100)
    print(f"  {title}")
    print("═" * 100)


def run_evaluation(checkpoint_dir=None, max_samples=None):
    section("MED SCRIBE — VALIDATION REPORT")
    print(f"  Timestamp : {datetime.now(timezone.utc).isoformat()}")
    print(f"  Checkpoint: {checkpoint_dir or 'None — baseline comparison only'}")

    dataset = load_primock_med()
    dataset, _, _ = decode_dataset(dataset)
    test_split = dataset["test"]
    if max_samples:
        test_split = test_split.select(range(min(max_samples, len(test_split))))

    n = len(test_split)
    print(f"\n  Test samples : {n}")

    references   = [row["sentence"] for row in test_split]
    # FIX: audio_array (16kHz decoded), NOT row["audio"]["array"] which doesn't exist
    audio_arrays = [np.array(row["audio_array"], dtype=np.float32) for row in test_split]

    print("\n  Loading base Whisper (no LoRA) — this is the BEFORE-training reference point ...")
    processor, base_model, device = load_base_model()

    print("  [BEFORE] Running baseline inference (no fine-tuning applied)...")
    baseline_transcripts = [transcribe(a, processor, base_model, device) for a in audio_arrays]

    if checkpoint_dir:
        print(f"\n  Loading LoRA adapter from {checkpoint_dir} — this is the AFTER-training model ...")
        lora_model = load_lora_on_base(base_model, checkpoint_dir).to(device)
        lora_model.eval()
        print("  [AFTER] Running fine-tuned inference...")
        lora_transcripts = [transcribe(a, processor, lora_model, device) for a in audio_arrays]
    else:
        print("\n  No checkpoint provided — AFTER column = BEFORE (no comparison possible)")
        lora_transcripts = baseline_transcripts[:]

    corrected_transcripts, all_corrections = [], []
    bank_entries_before = get_summary().get("total_errors", 0)
    for i, (pred, ref) in enumerate(zip(lora_transcripts, references)):
        log_errors(predicted=pred, reference=ref, audio_id=f"test_{i:04d}")
        corr, applied = correct_transcript(pred)
        corrected_transcripts.append(corr)
        all_corrections.append(applied)
    bank_entries_after = get_summary().get("total_errors", 0)
    new_bank_entries = bank_entries_after - bank_entries_before

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 1 — VISUAL: REFERENCE | BEFORE (baseline) | AFTER (fine-tuned)
    # ═══════════════════════════════════════════════════════════════════════
    section("SECTION 1 — BEFORE vs AFTER TRAINING (per-sample, visual)")
    print("  BEFORE = frozen base Whisper (no adapter). AFTER = base + trained LoRA adapter.\n")

    per_sample = []
    for i, (ref, base, lora, corr) in enumerate(zip(
            references, baseline_transcripts, lora_transcripts, corrected_transcripts)):

        bwer = jiwer.wer(normalise(ref), normalise(base))
        awer = jiwer.wer(normalise(ref), normalise(lora))
        cwer = jiwer.wer(normalise(ref), normalise(corr))
        delta = bwer - awer
        tag = "✅ IMPROVED" if delta > 0.01 else ("❌ REGRESSED" if delta < -0.01 else "➖ SAME")

        per_sample.append({
            "idx": i, "reference": ref, "before": base, "after": lora, "corrected": corr,
            "wer_before": round(bwer, 4), "wer_after": round(awer, 4), "wer_corrected": round(cwer, 4),
            "improvement": round(delta, 4), "tag": tag,
        })

        hr("─")
        print(f"  SAMPLE {i+1}/{n}   [{tag}]   WER before={bwer:.3f}  →  WER after={awer:.3f}  (Δ={delta:+.3f})")
        hr("─")
        print(f"  📋 REFERENCE (ground truth) : {ref[:140]}")
        print(f"  🔴 BEFORE (base Whisper)    : {base[:140]}")
        print(f"  🟢 AFTER  (LoRA fine-tuned) : {lora[:140]}")
        if corr != lora:
            print(f"  🏥 AFTER + bank correction  : {corr[:140]}   WER={cwer:.3f}")

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 2 — AGGREGATE METRICS (WER, Medical WER, Drug Accuracy, Correction Rate)
    # ═══════════════════════════════════════════════════════════════════════
    section("SECTION 2 — AGGREGATE METRICS  (Step 12)")
    print("""
  Metric definitions:
    WER                       : standard word error rate, all words.
    Medical WER                : WER computed only over reference words flagged as
                                  clinical (dosage patterns + terms seen in error bank).
    Drug Recognition Accuracy  : of reference drug/dosage tokens, fraction reproduced
                                  verbatim in the hypothesis.
    Correction Rate            : of words BEFORE (baseline) got wrong, fraction AFTER
                                  (fine-tuned) got right.
""")

    before_wer = compute_wer(references, baseline_transcripts)
    after_wer  = compute_wer(references, lora_transcripts)
    corr_wer   = compute_wer(references, corrected_transcripts)
    med_before = medical_wer(references, baseline_transcripts)
    med_after  = medical_wer(references, lora_transcripts)
    drug_before = drug_recognition_accuracy(references, baseline_transcripts)
    drug_after  = drug_recognition_accuracy(references, lora_transcripts)
    cr, fixed, total_err = correction_rate(baseline_transcripts, lora_transcripts, references)

    print(f"""
  ┌─────────────────────────────┬─────────────┬─────────────┬───────────┐
  │ Metric                      │ BEFORE      │ AFTER       │ Δ Change  │
  ├─────────────────────────────┼─────────────┼─────────────┼───────────┤
  │ WER (overall)                │ {before_wer:>10.4f}  │ {after_wer:>10.4f}  │ {before_wer-after_wer:>+8.4f}  │
  │ Medical WER                  │ {str(med_before.get('medical_wer')):>10}  │ {str(med_after.get('medical_wer')):>10}  │           │
  │ Drug Recognition Accuracy    │ {str(drug_before.get('drug_recognition_accuracy')):>10}  │ {str(drug_after.get('drug_recognition_accuracy')):>10}  │           │
  │ After bank correction (WER)  │             │ {corr_wer:>10.4f}  │           │
  └─────────────────────────────┴─────────────┴─────────────┴───────────┘

  Correction Rate (baseline errors fixed by LoRA) : {f'{cr:.4f} ({cr*100:.1f}% of {total_err} baseline errors fixed)' if cr is not None else 'N/A'}
""")

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 3 — MEDICAL ERROR BANK
    # ═══════════════════════════════════════════════════════════════════════
    section("SECTION 3 — MEDICAL ERROR BANK  (data-driven, grows every run)")

    bank = get_summary()
    top_errors = get_top_errors(20)

    print(f"""
  Total pairs logged      : {bank.get('total_pairs', 0)}
  Total errors logged     : {bank.get('total_errors', 0)}
  New entries this run    : {new_bank_entries}
  Running overall WER     : {bank.get('overall_wer', 0):.4f}
""")

    if top_errors:
        print(f"  {'Rank':<5} {'Term':<30} {'Error count'}")
        hr()
        for rank, (term, count) in enumerate(top_errors, 1):
            print(f"  {rank:<5} {term:<30} {count}")
    else:
        print("  Error bank is empty — this run just seeded it.")

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 4 — CONFUSED WORD PAIRS
    # ═══════════════════════════════════════════════════════════════════════
