"""
ranker.py — End-to-End Candidate Ranking Engine
================================================
Orchestrates the full pipeline:
    Load candidates → Build features → Score → Sort → Validate → Export

Public API
----------
    rank_candidates(candidates_iter, jd_text, config, top_n) → RankedResult
    export_csv(ranked_result, output_path) → Path
    validate_submission(df) → list[str]
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator, Iterator

import pandas as pd
from tqdm import tqdm

from src.features import build_candidate_features, extract_jd_features
from src.features.feature_builder import CandidateFeatures
from src.features.jd_features import JDFeatures
from .config import DEFAULT_CONFIG, RankingConfig
from .scorer import ScoreBreakdown, score_candidate
from .reasoning import generate_reasoning

log = logging.getLogger(__name__)


# =============================================================================
# Ranked result containers
# =============================================================================

@dataclass
class RankedCandidate:
    """One fully-scored, ranked candidate row ready for CSV export."""
    rank:         int
    candidate_id: str
    score:        float
    reasoning:    str
    breakdown:    ScoreBreakdown = field(repr=False)


@dataclass
class RankingResult:
    """Top-N ranked candidates + run metadata."""
    ranked:          list[RankedCandidate]
    total_processed: int
    total_errors:    int
    elapsed_seconds: float
    jd_features:     JDFeatures = field(repr=False)
    config:          RankingConfig = field(repr=False)


# =============================================================================
# JSONL streaming helpers
# =============================================================================

def _open_candidates(path: Path) -> Iterator[str]:
    """Yield raw JSON lines from a plain or gzip-compressed JSONL file."""
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            yield from fh
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            yield from fh


def stream_candidates(
    path: Path,
) -> Generator[dict[str, Any], None, None]:
    """
    Stream parsed candidate dicts from a JSONL(.gz) file.
    Malformed lines are logged and skipped.
    """
    for line_no, raw in enumerate(_open_candidates(path), start=1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            yield json.loads(raw)
        except json.JSONDecodeError as exc:
            log.warning("Line %d — JSON parse error: %s", line_no, exc)


# =============================================================================
# Core ranking function
# =============================================================================

def rank_candidates(
    candidates_path: Path,
    jd_text: str,
    config: RankingConfig = DEFAULT_CONFIG,
) -> RankingResult:
    """
    Score every candidate in *candidates_path* against *jd_text* and return
    the top-N ranked results.

    Algorithm
    ---------
    1. Parse JD once with ``extract_jd_features``.
    2. Stream candidates — build features + score in a single pass.
    3. Maintain a min-heap of the top-N scores (memory efficient).
    4. Sort final top-N by (score DESC, candidate_id ASC).
    5. Generate reasoning for each ranked candidate.
    6. Validate and return.

    Parameters
    ----------
    candidates_path : Path
        Path to candidates.jsonl or candidates.jsonl.gz
    jd_text : str
        Raw job description text.
    config : RankingConfig
        Scoring weights and top_n setting.

    Returns
    -------
    RankingResult
    """
    import heapq

    t0 = time.perf_counter()

    # ── Step 1: Parse JD ──────────────────────────────────────────────────
    log.info("Parsing job description …")
    jdf = extract_jd_features(jd_text)
    log.info(
        "JD: required_skills=%d  preferred_skills=%d  min_exp=%.1f",
        len(jdf.required_skills), len(jdf.preferred_skills), jdf.min_experience,
    )

    # ── Step 2: Stream + score ─────────────────────────────────────────────
    top_n = config.top_n

    # heap stores (score, not_honeypot, candidate_id, score_breakdown, candidate_features)
    # Using positive score in min-heap so the root heap[0] is the SMALLEST score in the top-K.
    # not_honeypot ensures honeypots (False/0) are smaller than legit candidates (True/1),
    # meaning honeypots are the first to get popped (they sit at the root).
    heap: list[tuple[float, bool, str, ScoreBreakdown, CandidateFeatures]] = []

    total_processed = 0
    total_errors    = 0

    pbar = tqdm(
        stream_candidates(candidates_path),
        desc="Ranking candidates",
        unit=" cands",
        dynamic_ncols=True,
        colour="cyan",
    )

    try:
        for record in pbar:
            total_processed += 1
            try:
                cf = build_candidate_features(record, jdf)
                sb = score_candidate(cf, config)
            except Exception as exc:
                total_errors += 1
                log.debug(
                    "Candidate %s — scoring failed: %s",
                    record.get("candidate_id", "?"),
                    exc,
                )
                continue

            is_honeypot = (sb.honeypot_risk > 0.7 or sb.risk_flags_count >= 3)
            entry = (sb.final_score, not is_honeypot, sb.candidate_id, sb, cf)

            if len(heap) < top_n:
                heapq.heappush(heap, entry)
            else:
                # Only push if this candidate beats the worst in the heap
                if entry > heap[0]:
                    heapq.heapreplace(heap, entry)

            if total_processed % 10_000 == 0:
                pbar.set_postfix(
                    processed=total_processed,
                    errors=total_errors,
                    heap=len(heap),
                    refresh=False,
                )
    finally:
        pbar.close()

    log.info(
        "Scoring complete — %d processed, %d errors, %d in top-%d pool.",
        total_processed, total_errors, len(heap), top_n,
    )

    # Sort by score DESC, not_honeypot DESC, candidate_id ASC
    top_candidates = sorted(
        heap,
        key=lambda x: (-x[3].final_score, not x[1], x[2]),
    )

    # ── Step 4: Generate reasoning and assign ranks ────────────────────────
    ranked: list[RankedCandidate] = []
    for rank_idx, (_, _, cid, sb, cf) in enumerate(top_candidates, start=1):
        reasoning = generate_reasoning(sb, cf, jdf)
        ranked.append(RankedCandidate(
            rank         = rank_idx,
            candidate_id = cid,
            score        = round(sb.final_score, config.score_precision),
            reasoning    = reasoning,
            breakdown    = sb,
        ))

    elapsed = time.perf_counter() - t0
    log.info("Ranking complete in %.2fs — top %d candidates selected.", elapsed, len(ranked))

    return RankingResult(
        ranked          = ranked,
        total_processed = total_processed,
        total_errors    = total_errors,
        elapsed_seconds = elapsed,
        jd_features     = jdf,
        config          = config,
    )


# =============================================================================
# CSV export
# =============================================================================

def export_csv(
    result: RankingResult,
    output_path: Path,
) -> Path:
    """
    Write the ranked candidates to a submission CSV file.

    Format: candidate_id, rank, score, reasoning
    Scores are written with 4 decimal places.
    Exactly ``config.top_n`` rows are written.

    Parameters
    ----------
    result : RankingResult
        Output of :func:`rank_candidates`.
    output_path : Path
        Destination CSV path (created if absent; parent dirs created).

    Returns
    -------
    Path
        Resolved path to the written file.
    """
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "candidate_id": rc.candidate_id,
            "rank":         rc.rank,
            "score":        f"{rc.score:.4f}",
            "reasoning":    rc.reasoning,
        }
        for rc in result.ranked
    ]

    df = pd.DataFrame(rows, columns=["candidate_id", "rank", "score", "reasoning"])
    df.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)

    log.info("CSV written → %s (%d rows)", output_path, len(df))
    return output_path


# =============================================================================
# Submission validator
# =============================================================================

def validate_submission(df: pd.DataFrame) -> list[str]:
    """
    Validate a submission DataFrame against hackathon requirements.

    Checks
    ------
    1. Exactly 100 rows.
    2. Required columns present.
    3. Unique candidate_id values.
    4. Ranks are exactly 1..100 (unique, complete).
    5. Scores are non-increasing (rank 1 ≥ rank 2 ≥ … ≥ rank 100).
    6. All scores are in [0, 1].

    Returns
    -------
    list[str]
        List of validation error messages.  Empty list → submission is valid.
    """
    errors: list[str] = []
    required_cols = {"candidate_id", "rank", "score", "reasoning"}

    # Column check
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")
        return errors   # can't proceed without required columns

    # Row count
    if len(df) != 100:
        errors.append(f"Expected 100 rows, got {len(df)}.")

    # Unique candidate IDs
    dupes = df["candidate_id"].duplicated().sum()
    if dupes:
        errors.append(f"Duplicate candidate_id values: {dupes} duplicates found.")

    # Ranks
    expected_ranks = set(range(1, 101))
    actual_ranks   = set(df["rank"].tolist())
    if actual_ranks != expected_ranks:
        missing = expected_ranks - actual_ranks
        extra   = actual_ranks   - expected_ranks
        if missing:
            errors.append(f"Missing ranks: {sorted(missing)[:10]}")
        if extra:
            errors.append(f"Unexpected ranks: {sorted(extra)[:10]}")

    # Score ordering
    try:
        scores = df.sort_values("rank")["score"].astype(float).tolist()
        for i in range(1, len(scores)):
            if scores[i] > scores[i - 1] + 1e-9:
                errors.append(
                    f"Score ordering violation at rank {i+1}: "
                    f"{scores[i]:.4f} > {scores[i-1]:.4f}"
                )
                break
    except ValueError as exc:
        errors.append(f"Non-numeric score values: {exc}")

    # Score range
    try:
        score_vals = df["score"].astype(float)
        if (score_vals < 0).any() or (score_vals > 1).any():
            errors.append("Scores outside [0, 1] range detected.")
    except ValueError:
        pass   # already caught above

    return errors


def validate_and_report(csv_path: Path) -> bool:
    """
    Load a CSV file, run :func:`validate_submission`, and log the result.

    Returns
    -------
    bool
        True if valid, False if errors found.
    """
    df = pd.read_csv(csv_path)
    errors = validate_submission(df)
    if errors:
        log.error("Submission validation FAILED (%d errors):", len(errors))
        for err in errors:
            log.error("  • %s", err)
        return False
    log.info("✅  Submission validation PASSED — %d rows, scores non-increasing.", len(df))
    return True
