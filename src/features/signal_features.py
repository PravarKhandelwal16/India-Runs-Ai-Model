"""
signal_features.py — Redrob Platform Signal Feature Extraction
===============================================================
Converts redrob_signals dict into normalised behavioural composite scores.

Normalisation strategy
----------------------
* **Z-score** is used for all continuous numeric signals:
      z = (x - population_mean) / population_std
  Population stats are hardcoded from outputs/signal_stats.csv (100k run).
* Sentinel values (-1) are handled explicitly per field (see SENTINEL_MAP).
* Boolean fields are cast to 0/1.
* Final composite scores are clipped to [0, 1] via a shifted sigmoid:
      sigmoid(z) = 1 / (1 + exp(-z))

Public functions
----------------
    extract_signal_features(candidate) → SignalFeatures
    extract_activity_features(candidate) → ActivityFeatures
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

log = logging.getLogger(__name__)

# ─── Schema field path ─────────────────────────────────────────────────────────
SIGNALS_KEY = "redrob_signals"

# ─── Population statistics (from outputs/signal_stats.csv, N=100,000) ─────────
# Format: field_name → (mean, std)
SIGNAL_POPULATION_STATS: dict[str, tuple[float, float]] = {
    "profile_completeness_score":  (56.7582,  17.274),
    "profile_views_received_30d":  (47.9853,  32.0517),
    "applications_submitted_30d":  (5.3904,   3.4948),
    "recruiter_response_rate":     (0.4366,   0.2141),
    "avg_response_time_hours":     (132.7027, 75.2379),
    "connection_count":            (345.6649, 208.1447),
    "endorsements_received":       (30.0686,  20.2427),
    "notice_period_days":          (87.3858,  36.5894),
    "github_activity_score":       (9.6192,   17.7613),  # -1 = no github
    "search_appearance_30d":       (117.5438, 92.8254),
    "saved_by_recruiters_30d":     (7.6587,   5.9214),
    "interview_completion_rate":   (0.6195,   0.1707),
    "offer_acceptance_rate":       (-0.4036,  0.7324),   # -1 = no offer history
}

# Sentinel values that mean "not applicable" (should be excluded from z-score)
SENTINEL_MAP: dict[str, float] = {
    "github_activity_score":  -1.0,   # no GitHub linked
    "offer_acceptance_rate":  -1.0,   # no offer history
}


# =============================================================================
# Helpers
# =============================================================================

def _safe_float(val: Any, default: float | None = None) -> float | None:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _sigmoid(z: float) -> float:
    """Map a z-score to (0, 1). z=0 → 0.5, z=+3 → 0.95, z=-3 → 0.05."""
    return 1.0 / (1.0 + math.exp(-z))


def _z_score(value: float, mean: float, std: float) -> float:
    if std == 0:
        return 0.0
    return (value - mean) / std


def _normalised(
    raw: float | None,
    field_name: str,
    invert: bool = False,
) -> float | None:
    """
    Z-score normalise a raw signal value.
    Returns None if the value is a sentinel (i.e. not applicable).
    """
    if raw is None:
        return None
    sentinel = SENTINEL_MAP.get(field_name)
    if sentinel is not None and math.isclose(raw, sentinel, abs_tol=1e-6):
        return None   # sentinel — exclude from composite

    mean, std = SIGNAL_POPULATION_STATS.get(field_name, (0.0, 1.0))
    z = _z_score(raw, mean, std)
    if invert:
        z = -z
    return _sigmoid(z)


def _safe_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def _days_since(date_str: str | None) -> float | None:
    """Return days between the given ISO date and today; None if unparseable."""
    if not date_str:
        return None
    try:
        d = date.fromisoformat(date_str)
        return (date.today() - d).days
    except (ValueError, TypeError):
        return None


# =============================================================================
# Signal Feature Dataclasses
# =============================================================================

@dataclass
class SignalFeatures:
    """
    Behavioural composite scores derived from redrob_signals.

    All scores are in [0, 1] (higher = better for candidate ranking).
    None means the signal was unavailable or a sentinel.
    """
    # Composites
    engagement_score:         float        = 0.0   # profile activity & applications
    responsiveness_score:     float        = 0.0   # recruiter interaction quality
    stability_score:          float        = 0.0   # long-term commitment signals
    recruiter_interest_score: float        = 0.0   # views / saves / search appearances

    # Individual normalised sub-signals (raw-valued for explainability)
    raw_response_rate:        float | None = None
    raw_interview_completion: float | None = None
    raw_offer_acceptance:     float | None = None
    raw_github_score:         float | None = None
    raw_notice_period_days:   float | None = None
    raw_connection_count:     float | None = None

    # Booleans as floats (0/1)
    open_to_work:             float        = 0.0
    willing_to_relocate:      float        = 0.0
    verified_email:           float        = 0.0
    verified_phone:           float        = 0.0
    linkedin_connected:       float        = 0.0
    verification_score:       float        = 0.0   # composite of the three booleans


@dataclass
class ActivityFeatures:
    """
    Platform activity and profile health features.
    """
    recent_activity_score:    float        = 0.0   # recency of last_active_date
    profile_completeness_score: float      = 0.0   # normalised completeness
    platform_engagement_score:float        = 0.0   # applications + views + saves
    days_since_last_active:   float | None = None
    days_since_signup:        float | None = None
    assessment_score_avg:     float | None = None  # avg across skill_assessment_scores
    assessment_coverage:      float        = 0.0   # fraction of skills assessed


# =============================================================================
# Public API
# =============================================================================

def extract_signal_features(candidate: dict[str, Any]) -> SignalFeatures:
    """
    Extract and normalise behavioural signal features from redrob_signals.

    Composites
    ----------
    engagement_score:
        applications_submitted_30d + recruiter_response_rate + interview_completion_rate

    responsiveness_score:
        avg_response_time_hours (inverted) + recruiter_response_rate

    stability_score:
        notice_period_days + offer_acceptance_rate (if not sentinel) + linkedin_connected

    recruiter_interest_score:
        profile_views_received_30d + search_appearance_30d + saved_by_recruiters_30d
    """
    sig: dict[str, Any] = candidate.get(SIGNALS_KEY, {}) or {}

    def _get(key: str) -> float | None:
        raw = sig.get(key)
        return _safe_float(raw)

    # ── Normalise individual signals ───────────────────────────────────────
    n_apps   = _normalised(_get("applications_submitted_30d"), "applications_submitted_30d")
    n_resp   = _normalised(_get("recruiter_response_rate"),   "recruiter_response_rate")
    n_icr    = _normalised(_get("interview_completion_rate"), "interview_completion_rate")
    n_rt     = _normalised(_get("avg_response_time_hours"),   "avg_response_time_hours",
                           invert=True)  # lower is better
    n_oar    = _normalised(_get("offer_acceptance_rate"),     "offer_acceptance_rate")
    n_views  = _normalised(_get("profile_views_received_30d"),"profile_views_received_30d")
    n_search = _normalised(_get("search_appearance_30d"),     "search_appearance_30d")
    n_saves  = _normalised(_get("saved_by_recruiters_30d"),   "saved_by_recruiters_30d")
    n_notice = _normalised(_get("notice_period_days"),        "notice_period_days",
                           invert=True)  # lower notice = more available
    n_conn   = _normalised(_get("connection_count"),          "connection_count")
    n_github = _normalised(_get("github_activity_score"),     "github_activity_score")
    n_end    = _normalised(_get("endorsements_received"),     "endorsements_received")

    # ── Composite: engagement_score ────────────────────────────────────────
    engagement_parts = [v for v in [n_apps, n_resp, n_icr] if v is not None]
    engagement = sum(engagement_parts) / len(engagement_parts) if engagement_parts else 0.0

    # ── Composite: responsiveness_score ───────────────────────────────────
    resp_parts = [v for v in [n_rt, n_resp] if v is not None]
    responsiveness = sum(resp_parts) / len(resp_parts) if resp_parts else 0.0

    # ── Composite: stability_score ─────────────────────────────────────────
    # Notice period: lower = more flexible (already inverted above)
    linkedin = float(_safe_bool(sig.get("linkedin_connected")))
    stability_parts = [v for v in [n_notice, n_oar] if v is not None]
    stability_parts.append(linkedin * 0.5 + 0.5)  # 0.5 if no linkedin, 1.0 if yes
    stability = sum(stability_parts) / len(stability_parts) if stability_parts else 0.0

    # ── Composite: recruiter_interest_score ───────────────────────────────
    ri_parts = [v for v in [n_views, n_search, n_saves] if v is not None]
    recruiter_interest = sum(ri_parts) / len(ri_parts) if ri_parts else 0.0

    # ── Boolean signals ────────────────────────────────────────────────────
    open_to_work   = float(_safe_bool(sig.get("open_to_work_flag")))
    relocate       = float(_safe_bool(sig.get("willing_to_relocate")))
    v_email        = float(_safe_bool(sig.get("verified_email")))
    v_phone        = float(_safe_bool(sig.get("verified_phone")))
    v_linkedin     = float(_safe_bool(sig.get("linkedin_connected")))
    verification   = (v_email + v_phone + v_linkedin) / 3.0

    return SignalFeatures(
        engagement_score         = round(min(1.0, max(0.0, engagement)),         4),
        responsiveness_score     = round(min(1.0, max(0.0, responsiveness)),     4),
        stability_score          = round(min(1.0, max(0.0, stability)),          4),
        recruiter_interest_score = round(min(1.0, max(0.0, recruiter_interest)), 4),
        raw_response_rate        = _get("recruiter_response_rate"),
        raw_interview_completion = _get("interview_completion_rate"),
        raw_offer_acceptance     = _get("offer_acceptance_rate"),
        raw_github_score         = _get("github_activity_score"),
        raw_notice_period_days   = _get("notice_period_days"),
        raw_connection_count     = _get("connection_count"),
        open_to_work             = open_to_work,
        willing_to_relocate      = relocate,
        verified_email           = v_email,
        verified_phone           = v_phone,
        linkedin_connected       = v_linkedin,
        verification_score       = round(verification, 4),
    )


def extract_activity_features(candidate: dict[str, Any]) -> ActivityFeatures:
    """
    Derive platform activity freshness and engagement features.

    recent_activity_score
        Decays exponentially with days since last_active_date.
        Score = exp(-days / 90)  → 1.0 if active today, 0.37 at 90 days, ~0 at 1yr.

    assessment_score_avg
        Mean of all skill_assessment_scores entries (0–100 scale, kept raw).
        None if no assessments taken.
    """
    sig: dict[str, Any] = candidate.get(SIGNALS_KEY, {}) or {}

    # ── Recent activity ────────────────────────────────────────────────────
    days_active = _days_since(sig.get("last_active_date"))
    if days_active is not None and days_active >= 0:
        recent_activity = math.exp(-days_active / 90.0)
    else:
        recent_activity = 0.0

    # ── Days since signup ──────────────────────────────────────────────────
    days_signup = _days_since(sig.get("signup_date"))

    # ── Profile completeness ───────────────────────────────────────────────
    pcs_raw = _safe_float(sig.get("profile_completeness_score"))
    pcs_norm = _normalised(pcs_raw, "profile_completeness_score")
    pcs_norm = pcs_norm if pcs_norm is not None else 0.0

    # ── Platform engagement ────────────────────────────────────────────────
    n_apps   = _normalised(
        _safe_float(sig.get("applications_submitted_30d")),
        "applications_submitted_30d"
    ) or 0.0
    n_views  = _normalised(
        _safe_float(sig.get("profile_views_received_30d")),
        "profile_views_received_30d"
    ) or 0.0
    n_saves  = _normalised(
        _safe_float(sig.get("saved_by_recruiters_30d")),
        "saved_by_recruiters_30d"
    ) or 0.0
    platform_eng = (n_apps + n_views + n_saves) / 3.0

    # ── Skill assessments ──────────────────────────────────────────────────
    assessment_scores: dict[str, Any] = sig.get("skill_assessment_scores") or {}
    if assessment_scores:
        scores = [
            v for v in assessment_scores.values()
            if isinstance(v, (int, float))
        ]
        avg_assessment = sum(scores) / len(scores) if scores else None
    else:
        avg_assessment = None

    # ── Assessment coverage ────────────────────────────────────────────────
    raw_skills = candidate.get("skills", []) or []
    total_skills = len(raw_skills)
    if total_skills > 0 and assessment_scores:
        assessed_names = {k.lower() for k in assessment_scores.keys()}
        candidate_skill_names = {
            (sk.get("name") or "").lower()
            for sk in raw_skills
            if sk.get("name")
        }
        coverage = len(assessed_names & candidate_skill_names) / total_skills
    else:
        coverage = 0.0

    return ActivityFeatures(
        recent_activity_score    = round(min(1.0, max(0.0, recent_activity)), 4),
        profile_completeness_score= round(pcs_norm, 4),
        platform_engagement_score = round(min(1.0, max(0.0, platform_eng)), 4),
        days_since_last_active   = days_active,
        days_since_signup        = days_signup,
        assessment_score_avg     = round(avg_assessment, 2) if avg_assessment is not None else None,
        assessment_coverage      = round(min(1.0, coverage), 4),
    )
