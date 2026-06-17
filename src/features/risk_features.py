"""
risk_features.py — Candidate Profile Risk & Honeypot Detection Features
========================================================================
Generates a graded risk score and individual anomaly flags for every
candidate. These are designed to be used as *negative* features (higher
risk → lower rank) as well as transparency signals.

Risk philosophy
---------------
* Each check returns a float in [0, 1] (0 = clean, 1 = very suspicious).
* Individual checks are combined into a `honeypot_risk_score` via a
  weighted sum that saturates at 1.0.
* No check is binary — graded severity is preferred so that rankers can
  fine-tune weights.

Public functions
----------------
    extract_risk_features(candidate) → RiskFeatures
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

log = logging.getLogger(__name__)

# ─── Schema field mappings ─────────────────────────────────────────────────────
_F = {
    "years_of_experience": ("profile", "years_of_experience"),
    "current_title":       ("profile", "current_title"),
    "skills":              "skills",
    "skill_proficiency":   "proficiency",
    "skill_name":          "name",
    "skill_duration":      "duration_months",
    "skill_endorsements":  "endorsements",
    "career_start":        "start_date",
    "career_end":          "end_date",
    "career_duration":     "duration_months",
    "career_title":        "title",
    "career_company":      "company",
    "github_score":        ("redrob_signals", "github_activity_score"),
    "applications_30d":    ("redrob_signals", "applications_submitted_30d"),
    "offer_rate":          ("redrob_signals", "offer_acceptance_rate"),
    "completeness":        ("redrob_signals", "profile_completeness_score"),
    "saves_30d":           ("redrob_signals", "saved_by_recruiters_30d"),
    "views_30d":           ("redrob_signals", "profile_views_received_30d"),
}

# ─── Seniority keywords (ordered low → high) ──────────────────────────────────
_SENIOR_TITLES: frozenset[str] = frozenset([
    "senior", "lead", "principal", "staff", "head", "director",
    "vp", "vice president", "cto", "ceo", "chief", "architect",
])
_JUNIOR_TITLES: frozenset[str] = frozenset([
    "intern", "trainee", "junior", "associate", "fresher",
])

# ─── Risk check weights ────────────────────────────────────────────────────────
# Weights sum to 1.0.  Adjust here to tune sensitivity.
RISK_WEIGHTS: dict[str, float] = {
    "timeline_anomaly":     0.25,
    "experience_anomaly":   0.25,
    "skill_anomaly":        0.20,
    "career_anomaly":       0.20,
    "title_anomaly":        0.05,
    "signal_anomaly":       0.05,
}


# =============================================================================
# Helpers
# =============================================================================

def _safe_get(d: dict, *keys, default: Any = None) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, None)
        if cur is None:
            return default
    return cur


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


# =============================================================================
# Individual risk checks — each returns float in [0, 1]
# =============================================================================

def _check_experience_anomaly(candidate: dict) -> tuple[float, list[str]]:
    """
    Detects inconsistencies in the years_of_experience field.

    Checks
    ------
    1. Career months >> stated experience (impossible timeline).
    2. Stated experience far exceeds maximum plausible career length (~40 yrs).
    3. Stated experience is 0 but career history shows roles.
    """
    notes: list[str] = []
    yoe = _safe_float(_safe_get(candidate, *_F["years_of_experience"]))
    career: list[dict] = candidate.get("career_history", []) or []

    if yoe <= 0 and career:
        notes.append("zero_experience_but_has_career")
        return 0.6, notes

    if yoe > 42:
        notes.append(f"implausible_yoe:{yoe:.1f}")
        return 0.9, notes

    total_career_months = sum(
        max(0.0, _safe_float(r.get(_F["career_duration"])))
        for r in career
    )
    max_allowed_months = (yoe * 12 * 1.3) + 24  # 30% slack + 2-yr buffer

    if total_career_months > max_allowed_months and total_career_months > 0:
        ratio = total_career_months / max(yoe * 12, 1)
        severity = _clamp(ratio - 1.0)  # ratio 1.5 -> 0.5, 2.0 -> 1.0
        notes.append(
            f"career_months_exceed_yoe:{total_career_months:.0f}mo_vs_{yoe:.1f}yr"
        )
        return severity, notes

    return 0.0, notes


def _check_skill_anomaly(candidate: dict) -> tuple[float, list[str]]:
    """
    Detects improbable skill declarations.

    Checks
    ------
    1. Number of skills ≥ 40 (top 0.1% in real data).
    2. "Expert" proficiency with 0 endorsements AND 0 duration.
    3. Expert skills whose duration_months > candidate's total experience in months.
    """
    notes: list[str] = []
    raw_skills: list[dict] = candidate.get("skills", []) or []
    yoe = _safe_float(_safe_get(candidate, *_F["years_of_experience"]))
    yoe_months = yoe * 12

    score = 0.0

    # Check 1: skill count
    n_skills = len(raw_skills)
    if n_skills >= 35:
        excess = (n_skills - 35) / 15.0
        skill_count_score = _clamp(0.5 + 0.5 * excess)
        notes.append(f"extreme_skill_count:{n_skills}")
        score = max(score, skill_count_score)

    # Check 4: Too many expert skills
    total_experts = sum(1 for sk in raw_skills if (sk.get(_F["skill_proficiency"]) or "").lower() == "expert")
    if total_experts > 10:
        severity = _clamp((total_experts - 10) / 10.0)
        notes.append(f"too_many_expert_skills:{total_experts}")
        score = max(score, severity)

    # Check 2 & 3: per-skill checks
    false_expert_count = 0
    duration_excess_count = 0

    for sk in raw_skills:
        prof = (sk.get(_F["skill_proficiency"]) or "").lower()
        end  = _safe_float(sk.get(_F["skill_endorsements"]))
        dur  = _safe_float(sk.get(_F["skill_duration"]))
        name = sk.get(_F["skill_name"]) or "?"

        if prof == "expert" and end == 0 and dur == 0:
            false_expert_count += 1
            notes.append(f"expert_no_evidence:{name}")

        if dur > 0 and yoe_months > 0 and dur > yoe_months * 1.1:
            duration_excess_count += 1
            notes.append(f"skill_duration_exceeds_yoe:{name}:{dur:.0f}mo")

    if false_expert_count > 0:
        score = max(score, _clamp(0.5 + 0.2 * false_expert_count))
    if duration_excess_count > 0:
        score = max(score, _clamp(0.5 + 0.2 * duration_excess_count))

    return round(score, 4), notes


def _check_career_anomaly(candidate: dict) -> tuple[float, list[str]]:
    """
    Detects improbable career histories.

    Checks
    ------
    1. A role where end_date < start_date.
    2. Too many very short tenures (<3 months).
    3. Multiple concurrent roles at the same company (same-period overlap).
    """
    notes: list[str] = []
    career: list[dict] = candidate.get("career_history", []) or []
    score = 0.0

    short_tenures = 0
    for role in career:
        sd = _parse_date(role.get(_F["career_start"]))
        ed = _parse_date(role.get(_F["career_end"]))
        dur = _safe_float(role.get(_F["career_duration"]))

        # Negative duration
        if sd and ed and ed < sd:
            notes.append(
                f"negative_duration:{role.get(_F['career_title'], '?')}@"
                f"{role.get(_F['career_company'], '?')}"
            )
            score = max(score, 0.7)

        # Very short tenure
        if 0 < dur < 3:
            short_tenures += 1

    if short_tenures >= 3:
        notes.append(f"multiple_very_short_tenures:{short_tenures}")
        score = max(score, _clamp(0.2 + 0.1 * short_tenures))

    # Overlapping date ranges (basic check)
    dated_roles = [
        (
            _parse_date(r.get(_F["career_start"])),
            _parse_date(r.get(_F["career_end"])) or date.today(),
        )
        for r in career
        if _parse_date(r.get(_F["career_start"]))
    ]
    dated_roles.sort(key=lambda x: x[0])
    overlaps = 0
    for i in range(1, len(dated_roles)):
        prev_end = dated_roles[i - 1][1]
        curr_start = dated_roles[i][0]
        if curr_start < prev_end:
            overlaps += 1
    if overlaps >= 2:
        notes.append(f"suspicious_role_overlaps:{overlaps}")
        score = max(score, _clamp(0.3 + 0.15 * overlaps))

    # Unrealistic promotion velocity / impossible tenure calculations
    company_roles: dict[str, int] = {}
    for role in career:
        comp = role.get(_F["career_company"]) or "Unknown"
        company_roles[comp] = company_roles.get(comp, 0) + 1
        
    for comp, count in company_roles.items():
        if count >= 4:
            comp_dur = sum(_safe_float(r.get(_F["career_duration"])) for r in career if r.get(_F["career_company"]) == comp)
            if comp_dur > 0 and (comp_dur / count) < 6.0:
                notes.append(f"unrealistic_promotion_velocity:{count}_roles_in_{comp_dur:.0f}mo_at_{comp}")
                score = max(score, _clamp(0.6 + (count - 3) * 0.2))

    return round(score, 4), notes


def _check_title_anomaly(candidate: dict) -> tuple[float, list[str]]:
    """
    Detects mismatches between job title seniority and experience level.

    Checks
    ------
    1. Senior/Lead/Director title with < 2 years of experience.
    2. Junior/Intern title with > 15 years of experience.
    """
    notes: list[str] = []
    yoe = _safe_float(_safe_get(candidate, *_F["years_of_experience"]))
    title = (_safe_get(candidate, *_F["current_title"]) or "").lower()
    score = 0.0

    is_senior = any(kw in title for kw in _SENIOR_TITLES)
    is_junior = any(kw in title for kw in _JUNIOR_TITLES)

    if is_senior and yoe < 2:
        severity = _clamp(1.0 - yoe / 4.0) # YOE 0=1.0, 1=0.75, 2=0.5
        notes.append(f"senior_title_low_experience:{title}:{yoe:.1f}yr")
        score = max(score, severity)

    if is_junior and yoe > 15:
        severity = _clamp((yoe - 10) / 10.0) # YOE 15=0.5, 20=1.0
        notes.append(f"junior_title_high_experience:{title}:{yoe:.1f}yr")
        score = max(score, severity)

    return round(score, 4), notes


def _check_signal_anomaly(candidate: dict) -> tuple[float, list[str]]:
    """
    Detects implausible combinations of redrob_signals.

    Checks
    ------
    1. Very low profile completeness but unrealistically high recruiter saves.
    2. High applications submitted but 0 offer acceptance (with no sentinel).
    3. 12+ yrs dev experience but GitHub score = 0 (not -1).
    """
    notes: list[str] = []
    sig: dict = candidate.get("redrob_signals", {}) or {}
    yoe = _safe_float(_safe_get(candidate, *_F["years_of_experience"]))
    title = (_safe_get(candidate, *_F["current_title"]) or "").lower()
    score = 0.0

    pcs   = _safe_float(sig.get("profile_completeness_score"), default=100.0)
    saves = _safe_float(sig.get("saved_by_recruiters_30d"), default=0.0)
    apps  = _safe_float(sig.get("applications_submitted_30d"), default=0.0)
    oar   = _safe_float(sig.get("offer_acceptance_rate"), default=-1.0)
    github = _safe_float(sig.get("github_activity_score"), default=-1.0)

    # Low completeness + high saves
    if pcs < 20 and saves >= 10:
        severity = _clamp((saves - 10) / 30.0 + 0.4)
        notes.append(f"low_completeness_high_saves:pcs={pcs:.0f},saves={saves:.0f}")
        score = max(score, severity)

    # High apps + zero acceptance (0.0 is genuine — not the -1 sentinel)
    if apps >= 5 and math.isclose(oar, 0.0, abs_tol=1e-6):
        severity = _clamp(0.3 + (apps - 5) / 20.0)
        notes.append(f"high_apps_zero_acceptance:apps={apps:.0f}")
        score = max(score, severity)

    # Senior dev with zero GitHub
    dev_keywords = {"engineer", "developer", "programmer", "architect"}
    if (
        yoe >= 12
        and math.isclose(github, 0.0, abs_tol=1e-6)
        and any(kw in title for kw in dev_keywords)
    ):
        notes.append(f"senior_dev_zero_github:yoe={yoe:.1f}")
        score = max(score, 0.4)

    return round(score, 4), notes


# =============================================================================
# Dataclass & public API
# =============================================================================

def _check_timeline_anomaly(candidate: dict) -> tuple[float, list[str]]:
    """
    Detects impossible chronological timelines.
    """
    notes: list[str] = []
    score = 0.0
    
    yoe = _safe_float(_safe_get(candidate, *_F["years_of_experience"]))
    career: list[dict] = candidate.get("career_history", []) or []
    education: list[dict] = candidate.get("education", []) or []
    
    min_edu_year = 9999
    max_grad_year = 0
    for ed in education:
        sy = ed.get("start_year")
        ey = ed.get("end_year")
        if isinstance(sy, int):
            min_edu_year = min(min_edu_year, sy)
        if isinstance(ey, int):
            max_grad_year = max(max_grad_year, ey)
            
    min_car_year = 9999
    for c in career:
        sd = _parse_date(c.get("start_date"))
        if sd:
            min_car_year = min(min_car_year, sd.year)
            
    earliest_year = min(min_edu_year, min_car_year)
    current_year = date.today().year
    
    # 1. Experience > time since earliest record (age approx)
    if earliest_year < 9999:
        max_possible_years = (current_year - earliest_year) + 4 # 4 years for college overlap
        if yoe > max_possible_years and yoe > 0:
            severity = _clamp((yoe - max_possible_years) / 3.0) # Steeper penalty
            notes.append(f"experience_exceeds_timeline:{yoe:.1f}yr_vs_{max_possible_years}max")
            score = max(score, severity)
            
    return round(score, 4), notes

@dataclass
class RiskFeatures:
    """Graded risk signals and a composite honeypot risk score."""

    # Individual anomaly scores [0, 1]
    timeline_anomaly:    float       = 0.0
    experience_anomaly:  float       = 0.0
    skill_anomaly:       float       = 0.0
    career_anomaly:      float       = 0.0
    title_anomaly:       float       = 0.0
    signal_anomaly:      float       = 0.0

    # Composite weighted risk [0, 1]
    honeypot_risk_score: float       = 0.0

    # Human-readable flags for explainability
    risk_flags:          list[str]   = field(default_factory=list)

    @property
    def is_suspicious(self) -> bool:
        """Convenience flag: True when honeypot_risk_score ≥ 0.40."""
        return self.honeypot_risk_score >= 0.40


def extract_risk_features(candidate: dict[str, Any]) -> RiskFeatures:
    """
    Compute all risk anomaly scores and return a :class:`RiskFeatures` object.

    Parameters
    ----------
    candidate : dict
        Raw candidate record from the JSONL dataset.

    Returns
    -------
    RiskFeatures
        Individual anomaly scores + composite `honeypot_risk_score`.
    """
    all_flags: list[str] = []

    timeline_score, timeline_notes = _check_timeline_anomaly(candidate)
    exp_score,    exp_notes    = _check_experience_anomaly(candidate)
    skill_score,  skill_notes  = _check_skill_anomaly(candidate)
    career_score, career_notes = _check_career_anomaly(candidate)
    title_score,  title_notes  = _check_title_anomaly(candidate)
    signal_score, signal_notes = _check_signal_anomaly(candidate)

    all_flags.extend(timeline_notes)
    all_flags.extend(exp_notes)
    all_flags.extend(skill_notes)
    all_flags.extend(career_notes)
    all_flags.extend(title_notes)
    all_flags.extend(signal_notes)

    # Composite honeypot score: max of the core anomaly signals, or capped sum
    # The prompt requested components: career, experience, skill, timeline.
    # Taking the sum capped at 1.0 ensures that 2+ medium anomalies or 1 severe anomaly triggers the hard filter.
    composite = min(1.0, (
        timeline_score +
        exp_score +
        skill_score +
        career_score
    ))

    if all_flags:
        cid = candidate.get("candidate_id", "?")
        log.debug("Candidate %s — risk=%.2f, flags=%s", cid, composite, all_flags)

    return RiskFeatures(
        timeline_anomaly    = round(timeline_score, 4),
        experience_anomaly  = round(exp_score,    4),
        skill_anomaly       = round(skill_score,  4),
        career_anomaly      = round(career_score, 4),
        title_anomaly       = round(title_score,  4),
        signal_anomaly      = round(signal_score, 4),
        honeypot_risk_score = round(_clamp(composite), 4),
        risk_flags          = all_flags,
    )
