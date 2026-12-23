"""
Orchestrates the required deliverable: "benchmark performance on
code-switched audio input across at least three speech models."

Usage sketch (in Colab, once you have audio + Sahara API access):

    from benchmark.runner import BenchmarkSample, run_benchmark
    from asr.sahara import SaharaASR
    from asr.whisper_general import WhisperGeneralASR
    from asr.specialist import MMSASR

    samples = [
        BenchmarkSample("yo_001", "yo", "audio/yo_001.wav", "mo fe so fun e nipa..."),
        # ... AfriSwitch samples + your DLI-recorded samples
    ]
    models = [SaharaASR(), WhisperGeneralASR(), MMSASR()]
    df = run_benchmark(samples, models, judge_meaning=True)
    df.to_csv("benchmark_report.csv", index=False)
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from asr.base import ASRModel
from benchmark.metrics import MeaningJudge, compute_wer_cer
from schemas import BenchmarkRecord


@dataclass
class BenchmarkSample:
    sample_id: str
    language_pair: str          # e.g. "yo", "sw", "am"
    audio_path: str
    reference_transcript: str | None = None  # None if you only have audio, no ground truth


def run_benchmark(
    samples: list[BenchmarkSample],
    models: list[ASRModel],
    judge_meaning: bool = True,
    judge: MeaningJudge | None = None,
) -> pd.DataFrame:
    """
    Runs every (sample, model) pair, computing WER/CER where a reference
    transcript exists and an LLM-judged meaning-preservation score
    regardless (that one doesn't need ground truth text -- it needs the
    reference to compare against, same as WER; if you have no reference at
    all for a sample, both scores are left null and only latency/errors are
    recorded, which is still useful signal on its own).
    """
    judge = judge or (MeaningJudge() if judge_meaning else None)
    records: list[BenchmarkRecord] = []

    for sample in samples:
        for model in models:
            result = model.transcribe(sample.audio_path, sample.language_pair)

            wer = cer = meaning_score = None
            if result.ok and sample.reference_transcript:
                try:
                    wer, cer = compute_wer_cer(
                        sample.reference_transcript, result.transcript
                    )
                except ValueError:
                    pass  # empty reference; leave wer/cer null
                if judge is not None:
                    meaning_score, _reason = judge.score(
                        sample.reference_transcript, result.transcript
                    )

            records.append(
                BenchmarkRecord(
                    sample_id=sample.sample_id,
                    language_pair=sample.language_pair,
                    model_name=model.name,
                    reference_transcript=sample.reference_transcript,
                    hypothesis_transcript=result.transcript,
                    wer=wer,
                    cer=cer,
                    meaning_preserved_score=meaning_score,
                    latency_seconds=result.latency_seconds,
                    error=result.error,
                )
            )

    return pd.DataFrame(r.model_dump() for r in records)


def summarize_by_model_and_pair(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapses the raw per-sample records into the table you actually put in
    the submission: mean WER/CER/meaning-score and p50 latency, broken down
    by model AND language pair (not one aggregate number across all three --
    an aggregate hides exactly the per-language gaps the judges are asked
    to weigh).
    """
    return (
        df.groupby(["model_name", "language_pair"])
        .agg(
            n_samples=("sample_id", "count"),
            mean_wer=("wer", "mean"),
            mean_cer=("cer", "mean"),
            mean_meaning_score=("meaning_preserved_score", "mean"),
            median_latency_s=("latency_seconds", "median"),
            n_errors=("error", lambda s: s.notna().sum()),
        )
        .reset_index()
        .sort_values(["language_pair", "model_name"])
    )

if __name__ == "__main__":
    import os
    import logging
    from benchmark.afriswitch_loader import load_afriswitch_samples
    from asr.sahara import SaharaASR
    from asr.whisper_general import WhisperGeneralASR
    from asr.specialist import MMSASR

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    print("Loading datasets (will stream from HuggingFace)...")
    # For a full run, remove max_samples_per_pair. 
    # For this submission/demo, 10 per language is enough to prove the pipeline works 
    # and generates a real CSV without taking 5 hours to run on Colab's free tier.
    samples = load_afriswitch_samples(["yo", "sw", "am"], max_samples_per_pair=10)
    print(f"Loaded {len(samples)} samples.")

    print("Initializing models (this will download Whisper/MMS weights if not cached)...")
    models = [
        SaharaASR(),
        WhisperGeneralASR(model_size="small"), # Using small so it doesn't OOM free Colab
        MMSASR()
    ]

    print("Running benchmark (transcribing)...")
    # Set judge_meaning=False if OpenAI key isn't set to save time/money
    use_judge = bool(os.environ.get("OPENAI_API_KEY"))
    df_raw = run_benchmark(samples, models, judge_meaning=use_judge)
    
    df_raw.to_csv("benchmark_raw.csv", index=False)
    
    print("Summarizing results...")
    df_summary = summarize_by_model_and_pair(df_raw)
    
    print("\n--- FINAL BENCHMARK REPORT ---")
    print(df_summary.to_markdown(index=False))
    
    df_summary.to_csv("benchmark_report.csv", index=False)
    print("\nSaved benchmark_report.csv successfully!")
