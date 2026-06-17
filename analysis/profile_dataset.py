#!/usr/bin/env python3
"""
=============================================================================
profile_dataset.py — Candidate Dataset Profiling Pipeline
=============================================================================
Analyzes a candidates.jsonl(.gz) file containing candidate profiles and
generates rich statistical insights, CSV exports, and a Markdown summary.

Usage:
    python analysis/profile_dataset.py \
        --input data/candidates.jsonl.gz \
        --output outputs/

Author : India Runs Hackathon
Python : 3.11+
=============================================================================
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Generator, Iterator

import pandas as pd
from tqdm import tqdm

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# =============================================================================
# Constants / configuration
# =============================================================================

# Experience bucket boundaries (years)
EXP_BUCKETS: list[tuple[float, float, str]] = [
    (0,   2,  "0–2 yrs"),
    (2,   5,  "2–5 yrs"),
    (5,   8,  "5–8 yrs"),
    (8,   12, "8–12 yrs"),
    (12, math.inf, "12+ yrs"),
]

# Numeric redrob_signals fields we want to summarise
NUMERIC_SIGNAL_FIELDS: list[str] = [
    "profile_completeness_score",
    "profile_views_received_30d",
    "applications_submitted_30d",
    "recruiter_response_rate",
    "avg_response_time_hours",
    "connection_count",
    "endorsements_received",
    "notice_period_days",
    "github_activity_score",
    "search_appearance_30d",
    "saved_by_recruiters_30d",
    "interview_completion_rate",
    "offer_acceptance_rate",
]

# Sentinel for "not a number / missing"
_MISSING = object()


# =============================================================================
# Data loading helpers
# =============================================================================

def _open_file(path: Path):
    """Return an appropriate file handle for plain or gzip-compressed files."""
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def stream_candidates(
    input_path: Path,
) -> Generator[tuple[int, dict[str, Any]], None, None]:
    """
    Lazily yield (line_number, record) tuples from a JSONL(.gz) file.
    Malformed lines are logged and skipped rather than crashing the pipeline.
    """
    line_no = 0
    with _open_file(input_path) as fh:
        for raw in fh:
            line_no += 1
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield line_no, json.loads(raw)
            except json.JSONDecodeError as exc:
                log.warning("Line %d — JSON parse error: %s", line_no, exc)


# =============================================================================
# Safe accessor helpers
# =============================================================================

def _get(record: dict, *keys, default=None):
    """Drill into a nested dict using successive keys, returning default on miss."""
    cur = record
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, _MISSING)
        if cur is _MISSING:
            return default
    return cur


def _safe_float(val, default: float | None = None) -> float | None:
    """Convert value to float; return default if not possible."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val, default: int | None = None) -> int | None:
    """Convert value to int; return default if not possible."""
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


# =============================================================================
# Five-number summary helper
# =============================================================================

def _five_stats(values: list[float]) -> dict[str, float]:
    """Return min/max/mean/median/std for a non-empty list of floats."""
    if not values:
        return {"min": float("nan"), "max": float("nan"),
                "mean": float("nan"), "median": float("nan"),
                "std": float("nan")}
    return {
        "min":    round(min(values), 4),
        "max":    round(max(values), 4),
        "mean":   round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "std":    round(statistics.pstdev(values), 4),
    }


# =============================================================================
# Single-pass data accumulator
# =============================================================================

class DataAccumulator:
    """
    Accumulates all statistics in a single O(N) pass over the dataset.
    Uses lightweight Python primitives (Counter, list) to stay memory-efficient.
    """

    def __init__(self) -> None:
        # ── Basic counters ─────────────────────────────────────────────────
        self.total: int = 0
        self.parse_errors: int = 0

        # ── Experience ─────────────────────────────────────────────────────
        self.experience_values: list[float] = []
        self.exp_bucket_counts: Counter[str] = Counter()

        # ── Skills ─────────────────────────────────────────────────────────
        self.skill_counter: Counter[str] = Counter()

        # ── Titles ─────────────────────────────────────────────────────────
        self.title_counter: Counter[str] = Counter()

        # ── Locations ──────────────────────────────────────────────────────
        self.location_counter: Counter[str] = Counter()

        # ── Behavioral signals ─────────────────────────────────────────────
        # signal_name → [values]
        self.signal_values: dict[str, list[float]] = {
            name: [] for name in NUMERIC_SIGNAL_FIELDS
        }

        # ── Missing data ───────────────────────────────────────────────────
        # field_path → {"total": int, "missing": int}
        self.field_stats: dict[str, dict[str, int]] = {}

        # ── Career stability ───────────────────────────────────────────────
        self.companies_per_candidate: list[int] = []
        self.avg_tenure_months_per_candidate: list[float] = []
        self.role_changes_per_candidate: list[int] = []

        # ── Honeypot candidates ─────────────────────────────────────────────
        # candidate_id → [reason strings]
        self.suspicious: dict[str, list[str]] = defaultdict(list)

    # ── Internal helpers ───────────────────────────────────────────────────

    def _track_field(self, field_path: str, value: Any) -> None:
        if field_path not in self.field_stats:
            self.field_stats[field_path] = {"total": 0, "missing": 0}
        self.field_stats[field_path]["total"] += 1
        if value is None or value == "" or value == [] or value == {}:
            self.field_stats[field_path]["missing"] += 1

    # ── Main ingest ────────────────────────────────────────────────────────

    def ingest(self, record: dict[str, Any]) -> None:
        """Process one candidate record and update all accumulators."""
        self.total += 1
        cid: str = record.get("candidate_id", f"UNKNOWN_{self.total}")
        profile: dict = record.get("profile", {})
        career: list[dict] = record.get("career_history", []) or []
        skills_raw: list[dict] = record.get("skills", []) or []
        signals: dict = record.get("redrob_signals", {}) or {}

        # ── Track top-level fields ─────────────────────────────────────────
        for top_field in ("candidate_id", "profile", "career_history",
                          "education", "skills", "certifications",
                          "languages", "redrob_signals"):
            self._track_field(top_field, record.get(top_field))

        # ── Profile fields ─────────────────────────────────────────────────
        for pf in ("anonymized_name", "headline", "summary", "location",
                   "country", "years_of_experience", "current_title",
                   "current_company", "current_company_size", "current_industry"):
            self._track_field(f"profile.{pf}", profile.get(pf))

        # ── Signal fields ──────────────────────────────────────────────────
        for sf in NUMERIC_SIGNAL_FIELDS + [
            "signup_date", "last_active_date", "open_to_work_flag",
            "preferred_work_mode", "willing_to_relocate",
            "verified_email", "verified_phone", "linkedin_connected",
            "expected_salary_range_inr_lpa", "skill_assessment_scores",
        ]:
            self._track_field(f"redrob_signals.{sf}", signals.get(sf))

        # ── Experience ─────────────────────────────────────────────────────
        yoe = _safe_float(profile.get("years_of_experience"))
        if yoe is not None:
            self.experience_values.append(yoe)
            for lo, hi, label in EXP_BUCKETS:
                if lo <= yoe < hi:
                    self.exp_bucket_counts[label] += 1
                    break

        # ── Skills ─────────────────────────────────────────────────────────
        skill_names: list[str] = []
        for sk in skills_raw:
            name = sk.get("name", "").strip()
            if name:
                self.skill_counter[name] += 1
                skill_names.append(name)

        # ── Titles ─────────────────────────────────────────────────────────
        current_title = profile.get("current_title", "").strip()
        if current_title:
            self.title_counter[current_title] += 1
        for role in career:
            t = (role.get("title") or "").strip()
            if t:
                self.title_counter[t] += 1

        # ── Locations ──────────────────────────────────────────────────────
        country = (profile.get("country") or "").strip()
        location = (profile.get("location") or "").strip()
        if country:
            self.location_counter[country] += 1
        if location:
            self.location_counter[location] += 1

        # ── Signals ────────────────────────────────────────────────────────
        for sig_name in NUMERIC_SIGNAL_FIELDS:
            raw_val = signals.get(sig_name)
            v = _safe_float(raw_val)
            if v is not None:
                self.signal_values[sig_name].append(v)

        # ── Career stability ───────────────────────────────────────────────
        if career:
            unique_companies = len({(r.get("company") or "").strip() for r in career})
            self.companies_per_candidate.append(unique_companies)

            durations = [
                d for d in (
                    _safe_float(r.get("duration_months")) for r in career
                ) if d is not None and d >= 0
            ]
            if durations:
                self.avg_tenure_months_per_candidate.append(
                    statistics.mean(durations)
                )

            # Role changes = number of distinct title transitions
            titles_seq = [(r.get("title") or "").strip() for r in career]
            role_changes = sum(
                1 for i in range(1, len(titles_seq))
                if titles_seq[i] != titles_seq[i - 1]
            )
            self.role_changes_per_candidate.append(role_changes)

        # ── Honeypot detection ─────────────────────────────────────────────
        self._flag_suspicious(cid, profile, career, skills_raw, signals, yoe)

    def _flag_suspicious(
        self,
        cid: str,
        profile: dict,
        career: list[dict],
        skills_raw: list[dict],
        signals: dict,
        yoe: float | None,
    ) -> None:
        """Apply heuristic rules and collect flags for suspicious profiles."""
        flags: list[str] = []

        # 1. Excessive skills (top 0.1% — use 50 as threshold)
        if len(skills_raw) >= 50:
            flags.append(f"extreme_skill_count:{len(skills_raw)}")

        # 2. Expert proficiency with near-zero endorsements and duration
        for sk in skills_raw:
            if (
                sk.get("proficiency") == "expert"
                and _safe_int(sk.get("endorsements"), 999) == 0
                and _safe_int(sk.get("duration_months"), 999) == 0
            ):
                flags.append(f"expert_skill_no_evidence:{sk.get('name')}")

        # 3. Senior title with very low experience (<2 yrs)
        if yoe is not None and yoe < 2:
            title_lower = (profile.get("current_title") or "").lower()
            senior_keywords = {"vp", "director", "chief", "head of", "principal",
                               "staff", "senior", "lead", "manager", "architect"}
            if any(kw in title_lower for kw in senior_keywords):
                flags.append(f"senior_title_low_experience:{yoe}yrs")

        # 4. Impossible total career duration vs years_of_experience
        if yoe is not None and career:
            total_career_months = sum(
                _safe_int(r.get("duration_months"), 0) or 0 for r in career
            )
            # Allow 20% slack for overlaps/gaps
            if total_career_months > (yoe * 12 * 1.2) + 24:
                flags.append(
                    f"career_months_exceed_experience:"
                    f"{total_career_months}mo_vs_{yoe}yrs"
                )

        # 5. Impossible career progression: roles end before they start
        for role in career:
            sd = role.get("start_date")
            ed = role.get("end_date")
            if sd and ed:
                try:
                    start = date.fromisoformat(sd)
                    end   = date.fromisoformat(ed)
                    if end < start:
                        flags.append(
                            f"negative_duration_role:{role.get('title')}@"
                            f"{role.get('company')}"
                        )
                except ValueError:
                    pass

        # 6. Offer acceptance rate anomaly: -1 is valid sentinel, but 0 with
        #    many applications submitted is suspicious.
        apps = _safe_int(signals.get("applications_submitted_30d"), 0) or 0
        oar  = _safe_float(signals.get("offer_acceptance_rate"))
        if apps >= 5 and oar == 0.0:
            flags.append(f"zero_offer_acceptance_high_apps:{apps}")

        # 7. Profile completeness very low but high recruiter saves
        pcs   = _safe_float(signals.get("profile_completeness_score"), 100)
        saves = _safe_int(signals.get("saved_by_recruiters_30d"), 0) or 0
        if pcs is not None and pcs < 20 and saves >= 10:
            flags.append(
                f"low_completeness_high_saves:{pcs:.0f}%_completeness_{saves}_saves"
            )

        # 8. Duplicate-like signal: zero github score but claims 12+ yrs dev exp
        github = _safe_float(signals.get("github_activity_score"))
        title_lower = (profile.get("current_title") or "").lower()
        dev_keywords = {"engineer", "developer", "programmer", "coder", "architect"}
        if (
            yoe is not None and yoe >= 12
            and github == 0.0
            and any(kw in title_lower for kw in dev_keywords)
        ):
            flags.append("senior_dev_zero_github_activity")

        if flags:
            for f in flags:
                self.suspicious[cid].append(f)


# =============================================================================
# Export functions
# =============================================================================

def export_experience_stats(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/experience_stats.csv."""
    log.info("Exporting experience_stats.csv …")
    stats = _five_stats(acc.experience_values)
    rows = [
        {"metric": "total_with_experience", "value": len(acc.experience_values)},
        {"metric": "min",    "value": stats["min"]},
        {"metric": "max",    "value": stats["max"]},
        {"metric": "mean",   "value": stats["mean"]},
        {"metric": "median", "value": stats["median"]},
        {"metric": "std",    "value": stats["std"]},
    ]
    # Add bucket distribution
    for _, _, label in EXP_BUCKETS:
        count = acc.exp_bucket_counts.get(label, 0)
        pct   = (count / len(acc.experience_values) * 100) if acc.experience_values else 0.0
        rows.append({
            "metric": f"bucket_{label}",
            "value":  f"{count} ({pct:.1f}%)",
        })
    pd.DataFrame(rows).to_csv(output_dir / "experience_stats.csv", index=False)
    log.info("  → experience_stats.csv written (%d rows)", len(rows))


def export_skill_frequency(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/skill_frequency.csv with top 100 skills."""
    log.info("Exporting skill_frequency.csv …")
    total_skill_occurrences = sum(acc.skill_counter.values())
    rows = []
    for skill, count in acc.skill_counter.most_common(100):
        pct = (count / acc.total * 100) if acc.total else 0.0
        rows.append({"skill": skill, "count": count,
                     "percentage": round(pct, 2)})
    pd.DataFrame(rows, columns=["skill", "count", "percentage"]).to_csv(
        output_dir / "skill_frequency.csv", index=False
    )
    log.info(
        "  → skill_frequency.csv written (%d unique skills, top 100 exported)",
        len(acc.skill_counter),
    )


def export_title_frequency(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/title_frequency.csv with top 50 titles."""
    log.info("Exporting title_frequency.csv …")
    rows = [
        {"title": title, "count": count}
        for title, count in acc.title_counter.most_common(50)
    ]
    pd.DataFrame(rows, columns=["title", "count"]).to_csv(
        output_dir / "title_frequency.csv", index=False
    )
    log.info("  → title_frequency.csv written (%d rows)", len(rows))


def export_location_frequency(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/location_frequency.csv."""
    log.info("Exporting location_frequency.csv …")
    rows = [
        {"location": loc, "count": count}
        for loc, count in acc.location_counter.most_common(100)
    ]
    pd.DataFrame(rows, columns=["location", "count"]).to_csv(
        output_dir / "location_frequency.csv", index=False
    )
    log.info("  → location_frequency.csv written (%d rows)", len(rows))


def export_signal_stats(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/signal_stats.csv with five-number summaries for each signal."""
    log.info("Exporting signal_stats.csv …")
    rows = []
    for signal_name in NUMERIC_SIGNAL_FIELDS:
        vals = acc.signal_values[signal_name]
        s = _five_stats(vals)
        rows.append({
            "signal":  signal_name,
            "n":       len(vals),
            "min":     s["min"],
            "max":     s["max"],
            "mean":    s["mean"],
            "median":  s["median"],
            "std":     s["std"],
        })
    pd.DataFrame(rows, columns=["signal", "n", "min", "max", "mean", "median", "std"]).to_csv(
        output_dir / "signal_stats.csv", index=False
    )
    log.info("  → signal_stats.csv written (%d signals)", len(rows))


def export_missing_data(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/missing_data.csv."""
    log.info("Exporting missing_data.csv …")
    rows = []
    for field, stats in sorted(acc.field_stats.items()):
        total   = stats["total"]
        missing = stats["missing"]
        pct     = (missing / total * 100) if total > 0 else 0.0
        rows.append({
            "field":              field,
            "total":              total,
            "missing":            missing,
            "missing_percentage": round(pct, 2),
        })
    pd.DataFrame(rows, columns=["field", "total", "missing", "missing_percentage"]).to_csv(
        output_dir / "missing_data.csv", index=False
    )
    log.info("  → missing_data.csv written (%d fields tracked)", len(rows))


def export_career_stats(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/career_stats.csv."""
    log.info("Exporting career_stats.csv …")
    companies_stats   = _five_stats(acc.companies_per_candidate)
    tenure_stats      = _five_stats(acc.avg_tenure_months_per_candidate)
    role_change_stats = _five_stats(acc.role_changes_per_candidate)

    rows: list[dict] = [
        {"metric": "candidates_with_career_data",
         "value":  len(acc.companies_per_candidate)},
    ]
    for k, v in companies_stats.items():
        rows.append({"metric": f"companies_per_candidate_{k}", "value": round(v, 4)})
    for k, v in tenure_stats.items():
        rows.append({"metric": f"avg_tenure_months_{k}", "value": round(v, 4)})
    for k, v in role_change_stats.items():
        rows.append({"metric": f"role_changes_{k}", "value": round(v, 4)})

    pd.DataFrame(rows).to_csv(output_dir / "career_stats.csv", index=False)
    log.info("  → career_stats.csv written")


def export_suspicious_profiles(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/suspicious_profiles.csv."""
    log.info("Exporting suspicious_profiles.csv …")
    rows = [
        {"candidate_id": cid, "reason": "; ".join(reasons)}
        for cid, reasons in acc.suspicious.items()
    ]
    pd.DataFrame(rows, columns=["candidate_id", "reason"]).to_csv(
        output_dir / "suspicious_profiles.csv", index=False
    )
    log.info(
        "  → suspicious_profiles.csv written (%d flagged candidates)", len(rows)
    )


# =============================================================================
# Markdown summary generation
# =============================================================================

def generate_summary(acc: DataAccumulator, output_dir: Path) -> None:
    """Write outputs/dataset_summary.md."""
    log.info("Generating dataset_summary.md …")
    exp_stats = _five_stats(acc.experience_values)
    top_skills = acc.skill_counter.most_common(10)
    top_titles = acc.title_counter.most_common(10)
    top_locations = acc.location_counter.most_common(10)
    signal_summary_lines = []
    for sig in NUMERIC_SIGNAL_FIELDS:
        vals = acc.signal_values[sig]
        if vals:
            s = _five_stats(vals)
            signal_summary_lines.append(
                f"| {sig} | {len(vals)} | {s['min']} | {s['max']} "
                f"| {s['mean']} | {s['median']} |"
            )

    # Missing data top offenders (highest missing%)
    missing_rows = [
        (f, s["total"], s["missing"],
         (s["missing"] / s["total"] * 100) if s["total"] else 0.0)
        for f, s in acc.field_stats.items()
    ]
    missing_rows.sort(key=lambda x: x[3], reverse=True)
    top_missing = missing_rows[:10]

    bucket_lines = "\n".join(
        f"| {label} | {acc.exp_bucket_counts.get(label, 0)} |"
        for _, _, label in EXP_BUCKETS
    )
    skill_lines = "\n".join(
        f"| {skill} | {count} | {count/acc.total*100:.1f}% |"
        for skill, count in top_skills
    )
    title_lines = "\n".join(
        f"| {title} | {count} |" for title, count in top_titles
    )
    loc_lines = "\n".join(
        f"| {loc} | {count} |" for loc, count in top_locations
    )
    signal_table = "\n".join(signal_summary_lines)
    missing_table = "\n".join(
        f"| {f} | {t} | {m} | {p:.1f}% |"
        for f, t, m, p in top_missing
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = f"""# Dataset Summary
_Generated: {now_str}_

---

## Candidate Count

| Metric | Value |
|--------|-------|
| Total records processed | **{acc.total:,}** |
| Parse errors skipped | {acc.parse_errors:,} |
| Candidates with experience data | {len(acc.experience_values):,} |
| Flagged suspicious profiles | {len(acc.suspicious):,} |

---

## Experience Insights

| Metric | Value |
|--------|-------|
| Min | {exp_stats['min']} yrs |
| Max | {exp_stats['max']} yrs |
| Mean | {exp_stats['mean']} yrs |
| Median | {exp_stats['median']} yrs |
| Std Dev | {exp_stats['std']} yrs |

### Distribution Buckets

| Bucket | Count |
|--------|-------|
{bucket_lines}

---

## Most Common Skills _(Top 10 of {len(acc.skill_counter):,} unique skills)_

| Skill | Count | % of Candidates |
|-------|-------|-----------------|
{skill_lines}

---

## Most Common Titles _(Top 10)_

| Title | Count |
|-------|-------|
{title_lines}

---

## Location Insights _(Top 10)_

| Location | Count |
|----------|-------|
{loc_lines}

---

## Behavioral Signal Insights

| Signal | N | Min | Max | Mean | Median |
|--------|---|-----|-----|------|--------|
{signal_table}

---

## Missing Data Findings _(Top 10 fields by missing %)_

| Field | Total | Missing | Missing % |
|-------|-------|---------|-----------|
{missing_table}

---

## Potential Ranking Features

The following fields show strong signal for candidate quality ranking:

1. **`profile_completeness_score`** — Proxy for how seriously a candidate takes their profile.
2. **`years_of_experience`** — Direct relevance indicator.
3. **`github_activity_score`** — Objective evidence of technical activity.
4. **`interview_completion_rate`** — Reliability signal.
5. **`recruiter_response_rate`** — Engagement quality.
6. **`skill_assessment_scores`** (aggregate) — Verified competency.
7. **`endorsements_received`** — Social proof.
8. **`connection_count`** — Network breadth.
9. **`open_to_work_flag`** — Immediate availability.
10. **`avg_response_time_hours`** (inverted) — Responsiveness.
11. **Education tier** (`tier_1` > `tier_2` > … ) — Prestige of institution.
12. **Career stability** (avg tenure, unique companies) — Retention risk.

---

## Potential Honeypot Indicators

Suspicious flags detected across **{len(acc.suspicious):,}** profiles. Key heuristics:

| Heuristic | Description |
|-----------|-------------|
| `extreme_skill_count` | ≥50 skills listed — statistically improbable |
| `expert_skill_no_evidence` | Expert proficiency with 0 endorsements & 0 duration months |
| `senior_title_low_experience` | Senior/Lead/Director title with <2 yrs total experience |
| `career_months_exceed_experience` | Sum of role durations substantially exceeds `years_of_experience` |
| `negative_duration_role` | A role's `end_date` precedes its `start_date` |
| `zero_offer_acceptance_high_apps` | 5+ applications submitted but offer acceptance = 0 |
| `low_completeness_high_saves` | <20% completeness but saved by ≥10 recruiters |
| `senior_dev_zero_github_activity` | 12+ yrs dev experience but GitHub score = 0 |

> ⚠️ These flags are probabilistic. Review `suspicious_profiles.csv` manually before discarding candidates.
"""

    (output_dir / "dataset_summary.md").write_text(md, encoding="utf-8")
    log.info("  → dataset_summary.md written")


# =============================================================================
# Main pipeline
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="profile_dataset",
        description=(
            "Candidate dataset profiling pipeline for the India Runs Hackathon.\n"
            "Streams a JSONL(.gz) file and produces statistical CSV/Markdown outputs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        type=Path,
        help="Path to candidates.jsonl or candidates.jsonl.gz",
    )
    parser.add_argument(
        "--output", "-o",
        default=Path("outputs"),
        type=Path,
        help="Directory where CSV and Markdown outputs will be written (default: outputs/)",
    )
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=None,
        help="Process only the first N records (useful for quick tests)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Configure logging level ────────────────────────────────────────────
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # ── Validate input ─────────────────────────────────────────────────────
    input_path: Path = args.input.resolve()
    if not input_path.exists():
        log.error("Input file not found: %s", input_path)
        sys.exit(1)
    log.info("Input  : %s  (%.1f MB)", input_path, input_path.stat().st_size / 1e6)

    # ── Prepare output directory ───────────────────────────────────────────
    output_dir: Path = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output : %s", output_dir)

    # ── Single-pass streaming accumulation ─────────────────────────────────
    acc = DataAccumulator()
    log.info("Starting single-pass streaming ingestion …")

    generator = stream_candidates(input_path)
    pbar = tqdm(
        generator,
        desc="Profiling candidates",
        unit=" records",
        dynamic_ncols=True,
        colour="green",
    )

    try:
        for line_no, record in pbar:
            if args.limit and acc.total >= args.limit:
                log.info("--limit %d reached, stopping early.", args.limit)
                break
            try:
                acc.ingest(record)
            except Exception as exc:
                acc.parse_errors += 1
                log.debug("Record at line %d raised: %s", line_no, exc)

            if acc.total % 10_000 == 0:
                pbar.set_postfix(
                    processed=acc.total,
                    suspicious=len(acc.suspicious),
                    refresh=False,
                )
    finally:
        pbar.close()

    log.info(
        "Ingestion complete — %d candidates processed, %d parse errors.",
        acc.total, acc.parse_errors,
    )

    # ── Export all outputs ─────────────────────────────────────────────────
    log.info("─" * 60)
    log.info("Exporting outputs to: %s", output_dir)
    export_experience_stats(acc, output_dir)
    export_skill_frequency(acc, output_dir)
    export_title_frequency(acc, output_dir)
    export_location_frequency(acc, output_dir)
    export_signal_stats(acc, output_dir)
    export_missing_data(acc, output_dir)
    export_career_stats(acc, output_dir)
    export_suspicious_profiles(acc, output_dir)
    generate_summary(acc, output_dir)

    log.info("─" * 60)
    log.info("✅  All outputs written to: %s", output_dir)
    log.info(
        "Files generated:\n  %s",
        "\n  ".join(sorted(str(p.name) for p in output_dir.glob("*"))),
    )


if __name__ == "__main__":
    main()
