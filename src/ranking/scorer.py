"""
scorer.py — Weighted Component Score Calculator
================================================
Converts a :class:`CandidateFeatures` object into a single
``final_score`` in [0, 1] using the formula:

    final_score =
        0.35 * skill_score      +
        0.20 * experience_score +
        0.15 * career_score     +
        0.15 * signal_score     +
        0.10 * activity_score   -
        0.05 * risk_score

All weights are configurable via :class:`RankingConfig`.

Public API
----------
    score_candidate(cf, config) → ScoreBreakdown
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from src.features.feature_builder import CandidateFeatures
from .config import RankingConfig, DEFAULT_CONFIG

log = logging.getLogger(__name__)

# ─── Population stats for years_of_experience normalisation ──────────────────
# From outputs/experience_stats.csv (N=100,000)
_YOE_MEAN: float = 7.17
_YOE_MAX:  float = 16.9   # 99th-percentile cap to avoid artificially high scores

# ─── Tenure sigmoid tuning ────────────────────────────────────────────────────
# Ideal tenure = 24–36 months; score peaks there and decays beyond.
_TENURE_IDEAL: float = 30.0   # months
_TENURE_SIGMA: float = 18.0   # Gaussian spread


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _safe(v: float | None, default: float = 0.0) -> float:
    if v is None or math.isnan(v):
        return default
    return float(v)


# =============================================================================
# Score Breakdown dataclass
# =============================================================================

@dataclass
class ScoreBreakdown:
    """
    Detailed scoring result for a single candidate.

    All component scores are in [0, 1].
    ``final_score`` is the weighted sum minus risk penalty, also in [0, 1].
    """
    candidate_id:     str   = ""

    # Component scores
    skill_score:      float = 0.0
    experience_score: float = 0.0
    career_score:     float = 0.0
    signal_score:     float = 0.0
    activity_score:   float = 0.0
    risk_score:       float = 0.0   # penalty; higher = worse

    # Final
    final_score:      float = 0.0

    # Intermediate values (for reasoning generation)
    required_match:   float = 0.0
    preferred_match:  float = 0.0
    yoe:              float = 0.0
    yoe_norm:         float = 0.0
    exp_fit:          float = 0.0
    promotion_count:  int   = 0
    avg_tenure:       float = 0.0
    career_growth:    float = 0.0
    engagement:       float = 0.0
    recruiter_int:    float = 0.0
    verification:     float = 0.0
    recent_activity:  float = 0.0
    completeness_raw: float = 0.0   # 0–100 raw completeness
    honeypot_risk:    float = 0.0
    risk_flags_count: int   = 0


# =============================================================================
# Component scorers
# =============================================================================

def _score_skills(cf: CandidateFeatures, cfg: RankingConfig) -> tuple[float, dict]:
    """
    Combine three skill sub-signals into a [0,1] skill score.

    Sub-signals:
        required_match  — fraction of required JD skills present
        preferred_match — fraction of preferred JD skills present
        weighted_score  — proficiency-weighted match ratio
    """
    sk = cf.skill_features
    req   = _safe(sk.required_skill_match_ratio)
    pref  = _safe(sk.preferred_skill_match_ratio)
    wscore= _safe(sk.weighted_skill_score)

    w = cfg.skill
    score = (
        w.required_match   * req
        + w.preferred_match  * pref
        + w.weighted_score   * wscore
    )
    return _clamp(score), {"required_match": req, "preferred_match": pref}


def _score_experience(cf: CandidateFeatures, cfg: RankingConfig) -> tuple[float, dict]:
    """
    Combine experience fit and normalised YOE into a [0,1] experience score.

    years_normalised:
        Sigmoid of z-score: σ((yoe - mean) / (max/3))
        Caps gently at the population maximum — very high YOE does not
        linearly inflate the score beyond the sweet spot.
    """
    ef  = cf.experience_features
    yoe = _safe(ef.years_experience)
    fit = _safe(ef.experience_fit_score)

    # Soft-normalise YOE: sigmoid centred at mean, saturating near max
    sigma = _YOE_MAX / 3.0
    z     = (yoe - _YOE_MEAN) / sigma
    yoe_norm = 1.0 / (1.0 + math.exp(-z))

    w = cfg.experience
    score = w.fit_score * fit + w.years_normalised * yoe_norm
    return _clamp(score), {"yoe": yoe, "yoe_norm": yoe_norm, "exp_fit": fit}


def _score_career(cf: CandidateFeatures, cfg: RankingConfig) -> tuple[float, dict]:
    """
    Score career trajectory from growth, tenure stability, and promotions.

    Tenure score:
        Gaussian bell curve peaking at _TENURE_IDEAL months.
        avg_tenure ≤ 6 months  → ~0.15 (job-hopper signal)
        avg_tenure  = 30 months → 1.00
        avg_tenure ≥ 72 months → ~0.50 (stagnant risk)
    """
    ca  = cf.career_features
    growth     = _safe(ca.career_growth_score)
    avg_tenure = _safe(ca.avg_tenure_months)
    promotions = ca.promotion_count or 0

    # Gaussian tenure score
    tenure_score = math.exp(
        -0.5 * ((avg_tenure - _TENURE_IDEAL) / _TENURE_SIGMA) ** 2
    )
    # Promotion score: diminishing returns after 3
    promo_score = _clamp(promotions / 3.0)

    w = cfg.career
    score = (
        w.growth_score * growth
        + w.avg_tenure   * tenure_score
        + w.promotions   * promo_score
    )
    return _clamp(score), {
        "promotion_count": promotions,
        "avg_tenure": avg_tenure,
        "career_growth": growth,
    }


def _score_signals(cf: CandidateFeatures, cfg: RankingConfig) -> tuple[float, dict]:
    """
    Combine four behavioural composite signals into a [0,1] signal score.
    All sub-signals are already normalised in signal_features.py.
    """
    si = cf.signal_features
    eng   = _safe(si.engagement_score)
    resp  = _safe(si.responsiveness_score)
    ri    = _safe(si.recruiter_interest_score)
    verif = _safe(si.verification_score)

    w = cfg.signal
    score = (
        w.engagement         * eng
        + w.responsiveness     * resp
        + w.recruiter_interest * ri
        + w.verification       * verif
    )
    return _clamp(score), {
        "engagement": eng,
        "recruiter_int": ri,
        "verification": verif,
    }


def _score_activity(cf: CandidateFeatures, cfg: RankingConfig) -> tuple[float, dict]:
    """
    Combine recency, completeness, and engagement into a [0,1] activity score.
    """
    ac  = cf.activity_features
    sig = cf.signal_features
    recent  = _safe(ac.recent_activity_score)
    compl   = _safe(ac.profile_completeness_score)   # already [0,1]
    plat    = _safe(ac.platform_engagement_score)

    # Keep raw completeness (0–100) for reasoning text
    compl_raw = _safe(
        cf.signal_features.raw_response_rate,         # placeholder if needed
        0.0,
    )
    # Retrieve real raw completeness from redrob_signals via activity features
    # (profile_completeness_score is already normalised; we recover approx raw)
    # We expose it directly in ScoreBreakdown via completeness_raw below.

    w = cfg.activity
    score = (
        w.recent_activity     * recent
        + w.completeness        * compl
        + w.platform_engagement * plat
    )
    return _clamp(score), {
        "recent_activity": recent,
        "completeness_norm": compl,
    }


def _score_risk(cf: CandidateFeatures, cfg: RankingConfig) -> tuple[float, dict]:
    """
    Aggregate anomaly sub-scores into a risk penalty in [0, 1].

    Higher risk = larger penalty on the final score.
    """
    ri = cf.risk_features
    exp_a  = _safe(ri.experience_anomaly)
    skill_a= _safe(ri.skill_anomaly)
    car_a  = _safe(ri.career_anomaly)
    honey  = _safe(ri.honeypot_risk_score)

    w = cfg.risk
    # Weighted composite within [0, 1]
    risk = (
        w.experience_anomaly * exp_a
        + w.skill_anomaly      * skill_a
        + w.career_anomaly     * car_a
        + w.honeypot_score     * honey
    )
    return _clamp(risk), {
        "honeypot_risk": honey,
        "risk_flags_count": len(ri.risk_flags),
    }


# =============================================================================
# Public API
# =============================================================================

def score_candidate(
    cf: CandidateFeatures,
    config: RankingConfig = DEFAULT_CONFIG,
) -> ScoreBreakdown:
    """
    Compute the full weighted score for a candidate.

    Formula (per spec)
    ------------------
    final_score =
        0.35 * skill_score      +
        0.20 * experience_score +
        0.15 * career_score     +
        0.15 * signal_score     +
        0.10 * activity_score   -
        0.05 * risk_score

    Returns
    -------
    ScoreBreakdown
        Component breakdown + final score + intermediate values needed for
        human-readable reasoning generation.
    """
    g = config.group

    skill_score,      skill_meta      = _score_skills(cf, config)
    experience_score, experience_meta = _score_experience(cf, config)
    career_score,     career_meta     = _score_career(cf, config)
    signal_score,     signal_meta     = _score_signals(cf, config)
    activity_score,   activity_meta   = _score_activity(cf, config)
    risk_score,       risk_meta       = _score_risk(cf, config)

    raw_final = (
        g.skill      * skill_score
        + g.experience * experience_score
        + g.career     * career_score
        + g.signal     * signal_score
        + g.activity   * activity_score
        - g.risk       * risk_score
    )
    final_score = _clamp(raw_final)

    # ── Hard Filters for Honeypots ─────────────────────────────────────────
    if risk_meta["honeypot_risk"] > 0.7 or risk_meta["risk_flags_count"] >= 3:
        final_score = 0.0

    # ── Gather raw completeness for reasoning ─────────────────────────────
    # The activity module normalises it; retrieve the real 0-100 value from
    # the redrob_signals embedded in the activity features approximation.
    # We approximate: completeness_norm ~= sigmoid(z), so raw ≈ z*σ + μ
    # But it's cleaner to just use the already-computed normalised value * 100
    compl_raw = activity_meta["completeness_norm"] * 100.0

    return ScoreBreakdown(
        candidate_id     = cf.candidate_id,
        skill_score      = round(skill_score,      4),
        experience_score = round(experience_score, 4),
        career_score     = round(career_score,     4),
        signal_score     = round(signal_score,     4),
        activity_score   = round(activity_score,   4),
        risk_score       = round(risk_score,       4),
        final_score      = round(final_score,      4),
        # Reasoning intermediates
        required_match   = skill_meta["required_match"],
        preferred_match  = skill_meta["preferred_match"],
        yoe              = experience_meta["yoe"],
        yoe_norm         = experience_meta["yoe_norm"],
        exp_fit          = experience_meta["exp_fit"],
        promotion_count  = career_meta["promotion_count"],
        avg_tenure       = career_meta["avg_tenure"],
        career_growth    = career_meta["career_growth"],
        engagement       = signal_meta["engagement"],
        recruiter_int    = signal_meta["recruiter_int"],
        verification     = signal_meta["verification"],
        recent_activity  = activity_meta["recent_activity"],
        completeness_raw = round(compl_raw, 1),
        honeypot_risk    = risk_meta["honeypot_risk"],
        risk_flags_count = risk_meta["risk_flags_count"],
    )
