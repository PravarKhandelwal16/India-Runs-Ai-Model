"""
feature_builder.py — Top-Level Candidate Feature Pipeline
==========================================================
Orchestrates all sub-modules to produce a single, flat feature dictionary
for each (candidate, JD) pair.

Public API
----------
    build_candidate_features(candidate, jd_features) → CandidateFeatures
    features_to_dict(cf: CandidateFeatures) → dict[str, float]
    features_to_vector(cf: CandidateFeatures, ordered_keys) → list[float]
"""

from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .candidate_features import (
    CareerFeatures,
    ExperienceFeatures,
    SkillFeatures,
    extract_career_features,
    extract_experience_features,
    extract_skill_features,
)
from .jd_features import JDFeatures
from .risk_features import RiskFeatures, extract_risk_features
from .signal_features import (
    ActivityFeatures,
    SignalFeatures,
    extract_activity_features,
    extract_signal_features,
)

log = logging.getLogger(__name__)


# =============================================================================
# Top-level feature container
# =============================================================================

@dataclass
class CandidateFeatures:
    """
    Complete feature bundle for one (candidate, JD) pair.

    Each sub-dataclass captures a cohesive group of features.
    Use :func:`features_to_dict` to flatten into a {name: value} mapping
    suitable for tabular models or JSONL export.
    """
    candidate_id:        str             = ""
    skill_features:      SkillFeatures   = field(default_factory=SkillFeatures)
    experience_features: ExperienceFeatures = field(default_factory=ExperienceFeatures)
    career_features:     CareerFeatures  = field(default_factory=CareerFeatures)
    signal_features:     SignalFeatures  = field(default_factory=SignalFeatures)
    activity_features:   ActivityFeatures= field(default_factory=ActivityFeatures)
    risk_features:       RiskFeatures    = field(default_factory=RiskFeatures)

    # Build metadata
    build_time_ms: float = 0.0


# =============================================================================
# Feature flattening helpers
# =============================================================================

def _flatten_dataclass(obj: Any, prefix: str = "") -> dict[str, float | int | bool | str | None]:
    """
    Recursively flatten a dataclass into a {prefix__fieldname: value} dict.
    Skips fields that are lists (e.g. missing_required_skills, risk_flags).
    """
    out: dict[str, Any] = {}
    for f in dataclasses.fields(obj):
        val = getattr(obj, f.name)
        key = f"{prefix}__{f.name}" if prefix else f.name
        if dataclasses.is_dataclass(val):
            out.update(_flatten_dataclass(val, prefix=key))
        elif isinstance(val, (list, dict)):
            # Exclude complex nested objects; keep length as scalar
            out[f"{key}__count"] = len(val)
        else:
            out[key] = val
    return out


def features_to_dict(cf: CandidateFeatures) -> dict[str, Any]:
    """
    Flatten a :class:`CandidateFeatures` into a key→value dict.

    Only numeric, boolean (as 0/1), and None values are included.
    List fields are replaced by their count.  The candidate_id is preserved
    as a string.
    """
    out: dict[str, Any] = {"candidate_id": cf.candidate_id}
    for group_name, group_obj in [
        ("skill",       cf.skill_features),
        ("experience",  cf.experience_features),
        ("career",      cf.career_features),
        ("signal",      cf.signal_features),
        ("activity",    cf.activity_features),
        ("risk",        cf.risk_features),
    ]:
        flat = _flatten_dataclass(group_obj, prefix=group_name)
        # Cast booleans to int for numeric pipelines
        for k, v in flat.items():
            if isinstance(v, bool):
                flat[k] = int(v)
        out.update(flat)
    out["build_time_ms"] = cf.build_time_ms
    return out


def features_to_vector(
    cf: CandidateFeatures,
    ordered_keys: list[str],
    missing_fill: float = 0.0,
) -> list[float]:
    """
    Return a fixed-length numeric vector for *cf* using *ordered_keys*.

    Parameters
    ----------
    cf : CandidateFeatures
        Feature container to serialise.
    ordered_keys : list[str]
        Desired column order (e.g. from FEATURE_COLUMNS constant below).
    missing_fill : float
        Value to use when a key is absent or None.

    Returns
    -------
    list[float]
        Values aligned to *ordered_keys*.
    """
    flat = features_to_dict(cf)
    return [
        float(flat.get(k, missing_fill) or missing_fill)
        for k in ordered_keys
    ]


# =============================================================================
# Canonical feature column order
# =============================================================================
# This is the recommended ordering for downstream ranking models.
# Higher-impact features are placed earlier (useful for feature importance
# analysis and truncation experiments).

FEATURE_COLUMNS: list[str] = [
    # ── Skill features (highest JD-alignment signal) ──────────────────────
    "skill__weighted_skill_score",
    "skill__required_skill_match_ratio",
    "skill__preferred_skill_match_ratio",
    "skill__skill_overlap_count",
    "skill__missing_required_skills__count",
    "skill__total_candidate_skills",
    "skill__avg_endorsements",
    "skill__avg_skill_duration_months",
    # ── Experience features ────────────────────────────────────────────────
    "experience__experience_fit_score",
    "experience__years_experience",
    "experience__experience_gap",
    "experience__exp_z_score",
    "experience__is_overqualified",
    "experience__is_underqualified",
    # ── Career features ────────────────────────────────────────────────────
    "career__career_growth_score",
    "career__promotion_count",
    "career__avg_tenure_months",
    "career__company_count",
    "career__role_changes",
    "career__industry_diversity",
    "career__has_current_role",
    "career__current_tenure_months",
    # ── Signal features ────────────────────────────────────────────────────
    "signal__engagement_score",
    "signal__responsiveness_score",
    "signal__recruiter_interest_score",
    "signal__stability_score",
    "signal__verification_score",
    "signal__open_to_work",
    "signal__willing_to_relocate",
    "signal__raw_github_score",
    "signal__raw_response_rate",
    "signal__raw_interview_completion",
    "signal__raw_offer_acceptance",
    "signal__raw_notice_period_days",
    "signal__raw_connection_count",
    # ── Activity features ──────────────────────────────────────────────────
    "activity__recent_activity_score",
    "activity__profile_completeness_score",
    "activity__platform_engagement_score",
    "activity__assessment_score_avg",
    "activity__assessment_coverage",
    "activity__days_since_last_active",
    "activity__days_since_signup",
    # ── Risk features (negative signals) ──────────────────────────────────
    "risk__honeypot_risk_score",
    "risk__experience_anomaly",
    "risk__skill_anomaly",
    "risk__career_anomaly",
    "risk__title_anomaly",
    "risk__signal_anomaly",
    "risk__risk_flags__count",
]


# =============================================================================
# Main builder
# =============================================================================

def build_candidate_features(
    candidate: dict[str, Any],
    jd_features: JDFeatures,
) -> CandidateFeatures:
    """
    Run the full feature engineering pipeline for one candidate vs. one JD.

    This function is the sole public entry-point for downstream scoring.
    It calls all sub-extractors in dependency order and packages results
    into a :class:`CandidateFeatures` container.

    Parameters
    ----------
    candidate : dict
        Raw candidate record (as loaded from candidates.jsonl).
    jd_features : JDFeatures
        Pre-parsed JD features (call :func:`extract_jd_features` once per JD,
        then reuse across all candidates).

    Returns
    -------
    CandidateFeatures
        Fully populated feature container.

    Examples
    --------
    >>> from src.features import extract_jd_features, build_candidate_features
    >>> jdf = extract_jd_features(open("job_description.txt").read())
    >>> cf  = build_candidate_features(candidate_record, jdf)
    >>> vec = features_to_vector(cf, FEATURE_COLUMNS)
    """
    t0 = time.perf_counter()
    cid = candidate.get("candidate_id", "UNKNOWN")

    try:
        skill_feats = extract_skill_features(candidate, jd_features)
    except Exception as exc:
        log.error("Candidate %s — skill extraction failed: %s", cid, exc)
        skill_feats = SkillFeatures()

    try:
        exp_feats = extract_experience_features(candidate, jd_features)
    except Exception as exc:
        log.error("Candidate %s — experience extraction failed: %s", cid, exc)
        exp_feats = ExperienceFeatures()

    try:
        career_feats = extract_career_features(candidate)
    except Exception as exc:
        log.error("Candidate %s — career extraction failed: %s", cid, exc)
        career_feats = CareerFeatures()

    try:
        signal_feats = extract_signal_features(candidate)
    except Exception as exc:
        log.error("Candidate %s — signal extraction failed: %s", cid, exc)
        signal_feats = SignalFeatures()

    try:
        activity_feats = extract_activity_features(candidate)
    except Exception as exc:
        log.error("Candidate %s — activity extraction failed: %s", cid, exc)
        activity_feats = ActivityFeatures()

    try:
        risk_feats = extract_risk_features(candidate)
    except Exception as exc:
        log.error("Candidate %s — risk extraction failed: %s", cid, exc)
        risk_feats = RiskFeatures()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return CandidateFeatures(
        candidate_id        = cid,
        skill_features      = skill_feats,
        experience_features = exp_feats,
        career_features     = career_feats,
        signal_features     = signal_feats,
        activity_features   = activity_feats,
        risk_features       = risk_feats,
        build_time_ms       = round(elapsed_ms, 3),
    )
