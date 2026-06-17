#!/usr/bin/env python3
"""
run_ranker.py — CLI Entry Point for the Candidate Ranking Pipeline
==================================================================
Produces a submission-ready CSV from a JSONL candidate file and a
plain-text job description.

Usage
-----
    python run_ranker.py \\
        --candidates data/candidates.jsonl.gz \\
        --jd         data/job_description.md  \\
        --out        submission.csv

    # With optional config override:
    python run_ranker.py \\
        --candidates data/candidates.jsonl  \\
        --jd         data/job_description.md \\
        --out        submission.csv          \\
        --config     ranking_config.yaml    \\
        --top-n      100                    \\
        --log-level  INFO

Exit codes
----------
    0  — Success (CSV written and validated)
    1  — Validation errors or fatal runtime error
    2  — Bad arguments (file not found etc.)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


# ─── Make project root importable regardless of CWD ──────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_ranker",
        description=(
            "India Runs Hackathon — Candidate Ranking Pipeline\n"
            "Produces a submission-ready top-100 CSV from a JSONL candidate file."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_ranker.py --candidates data/candidates.jsonl --jd data/jd.md --out submission.csv
  python run_ranker.py -c candidates.jsonl.gz -j job_description.md -o out.csv --top-n 100
        """,
    )
    parser.add_argument(
        "--candidates", "-c",
        required=True,
        type=Path,
        metavar="PATH",
        help="Path to candidates.jsonl or candidates.jsonl.gz",
    )
    parser.add_argument(
        "--jd", "-j",
        required=True,
        type=Path,
        metavar="PATH",
        help="Path to job description text/markdown file",
    )
    parser.add_argument(
        "--out", "-o",
        required=True,
        type=Path,
        metavar="PATH",
        help="Output CSV path (e.g. submission.csv)",
    )
    parser.add_argument(
        "--config", "-cfg",
        type=Path,
        default=None,
        metavar="YAML",
        help="Optional YAML config file to override default scoring weights",
    )
    parser.add_argument(
        "--top-n", "-n",
        type=int,
        default=100,
        metavar="N",
        help="Number of top candidates to return (default: 100)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip submission validation after writing CSV",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _setup_logging(args.log_level)
    log = logging.getLogger("run_ranker")

    # ── Import after path setup ────────────────────────────────────────────
    from src.ranking import (
        rank_candidates,
        export_csv,
        validate_and_report,
        load_config,
        DEFAULT_CONFIG,
    )

    # ── Validate inputs ────────────────────────────────────────────────────
    candidates_path = args.candidates.resolve()
    if not candidates_path.exists():
        log.error("Candidates file not found: %s", candidates_path)
        return 2

    jd_path = args.jd.resolve()
    if not jd_path.exists():
        log.error("JD file not found: %s", jd_path)
        return 2

    # ── Load JD text ───────────────────────────────────────────────────────
    jd_text = jd_path.read_text(encoding="utf-8", errors="replace")
    if not jd_text.strip():
        log.error("JD file is empty: %s", jd_path)
        return 2

    # ── Load config ────────────────────────────────────────────────────────
    if args.config:
        config = load_config(args.config)
    else:
        config = DEFAULT_CONFIG

    # Override top_n from CLI flag
    config.top_n = args.top_n

    # ── Print run header ───────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("India Runs Hackathon — Candidate Ranking Pipeline")
    log.info("=" * 60)
    log.info("Candidates : %s  (%.1f MB)",
             candidates_path,
             candidates_path.stat().st_size / 1e6)
    log.info("JD file    : %s", jd_path)
    log.info("Output     : %s", args.out.resolve())
    log.info("Top-N      : %d", config.top_n)
    log.info("Weights    : skill=%.2f  exp=%.2f  career=%.2f  signal=%.2f  "
             "activity=%.2f  risk=%.2f",
             config.group.skill, config.group.experience,
             config.group.career, config.group.signal,
             config.group.activity, config.group.risk)
    log.info("-" * 60)

    # ── Run ranking ────────────────────────────────────────────────────────
    try:
        result = rank_candidates(
            candidates_path=candidates_path,
            jd_text=jd_text,
            config=config,
        )
    except Exception as exc:
        log.error("Ranking failed with unexpected error: %s", exc, exc_info=True)
        return 1

    # ── Export CSV ─────────────────────────────────────────────────────────
    try:
        out_path = export_csv(result, args.out)
    except Exception as exc:
        log.error("CSV export failed: %s", exc, exc_info=True)
        return 1

    # ── Print summary ──────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("Run Summary")
    log.info("=" * 60)
    log.info("  Total processed  : %d candidates", result.total_processed)
    log.info("  Errors skipped   : %d", result.total_errors)
    log.info("  Elapsed          : %.2fs", result.elapsed_seconds)
    log.info("  Throughput       : %.0f candidates/sec",
             result.total_processed / max(result.elapsed_seconds, 0.001))
    log.info("  Output           : %s", out_path)

    if result.ranked:
        top = result.ranked[0]
        bot = result.ranked[-1]
        log.info("  Score range      : %.4f (rank 1)  →  %.4f (rank %d)",
                 top.score, bot.score, bot.rank)
        log.info("  Top candidate    : %s", top.candidate_id)
        log.info("  Top reasoning    : %s", top.reasoning)

    # ── Validate ───────────────────────────────────────────────────────────
    if not args.no_validate:
        log.info("-" * 60)
        valid = validate_and_report(out_path)
        if not valid:
            return 1

    log.info("=" * 60)
    log.info("✅  Done — submission written to: %s", out_path)
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
