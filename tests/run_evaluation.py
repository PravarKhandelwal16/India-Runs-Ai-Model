"""
run_evaluation.py — CLI Entry Point for Evaluation Framework
=============================================================
Runs the complete ranking pipeline, validates outputs, measures performance,
and generates an evaluation markdown report.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tracemalloc
from pathlib import Path
import pandas as pd

# ─── Make project root importable regardless of CWD ──────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.ranking.ranker import rank_candidates, export_csv, validate_submission
from src.ranking.config import load_config, DEFAULT_CONFIG
from tests.performance_checks import extract_performance_metrics, export_performance_json
from tests.quality_checks import extract_quality_metrics, export_diagnostics_json, export_top20_csv
from tests.report_generator import generate_markdown_report

def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="India Runs Hackathon — Ranking Evaluation Framework"
    )
    parser.add_argument("--candidates", "-c", required=True, type=Path)
    parser.add_argument("--jd", "-j", required=True, type=Path)
    parser.add_argument("--submission", "-s", required=True, type=Path)
    parser.add_argument("--config", "-cfg", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _setup_logging(args.log_level)
    log = logging.getLogger("run_evaluation")

    candidates_path = args.candidates.resolve()
    jd_path = args.jd.resolve()
    submission_path = args.submission.resolve()

    outputs_dir = args.out_dir.resolve()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    jd_text = jd_path.read_text(encoding="utf-8", errors="replace")
    config = load_config(args.config) if args.config else DEFAULT_CONFIG

    log.info("Starting Evaluation Pipeline...")

    # Start Memory Tracking
    tracemalloc.start()

    # 1. Pipeline Test
    try:
        result = rank_candidates(candidates_path, jd_text, config)
    except Exception as e:
        log.error("Pipeline crashed during ranking: %s", e, exc_info=True)
        return 1
        
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Export submission CSV to test formatting
    try:
        export_csv(result, submission_path)
    except Exception as e:
        log.error("Failed to export submission CSV: %s", e, exc_info=True)
        return 1

    # 2. Performance Testing
    perf_metrics = extract_performance_metrics(result, peak_memory)
    export_performance_json(perf_metrics, str(outputs_dir / "performance_metrics.json"))
    log.info("Performance metrics extracted and saved.")

    # 3. Output Validation
    df = pd.read_csv(submission_path)
    validation_errors = validate_submission(df)
    
    # Also check reasoning length/emptiness 
    if df["reasoning"].isnull().any():
        validation_errors.append("Empty reasoning string detected.")

    # 4. & 5. & 6. & 7. Quality Analysis
    qual_metrics = extract_quality_metrics(result)
    export_diagnostics_json(qual_metrics, str(outputs_dir / "ranking_diagnostics.json"))
    export_top20_csv(result, str(outputs_dir / "top20_analysis.csv"))
    log.info("Quality metrics extracted and saved.")

    # 8. Generate Report
    report_path = outputs_dir / "evaluation_report.md"
    generate_markdown_report(perf_metrics, qual_metrics, validation_errors, str(report_path))
    
    log.info("Evaluation complete! Report generated at: %s", report_path)
    
    if validation_errors:
        log.error("Evaluation completed with %d validation errors.", len(validation_errors))
        return 1
        
    return 0

if __name__ == "__main__":
    sys.exit(main())
