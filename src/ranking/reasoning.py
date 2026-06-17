"""
reasoning.py — Human-Readable Ranking Explanation Generator
============================================================
Generates 1–2 sentence explanations grounded in real candidate facts.

Design principles
-----------------
* **No hallucination**: every claim references a computed feature value.
* **Positive first**: open with the strongest signal, then note concerns.
* **Concise**: target 140–200 characters per explanation.
* **Factual format**: mirrors the sample submission style:
    "Strong match with 85% required skills, 6 years relevant experience,
     positive engagement signals, and steady career growth."

Public API
----------
    generate_reasoning(sb, cf, jd_features) → str
"""

from __future__ import annotations

import math
from typing import Any

from src.features.feature_builder import CandidateFeatures
from src.features.jd_features import JDFeatures
from .scorer import ScoreBreakdown


# ─── Threshold constants (tune without touching logic) ────────────────────────
_SKILL_STRONG:   float = 0.70   # required_match ≥ this → "strong skill match"
_SKILL_MODERATE: float = 0.40   # required_match ≥ this → "partial skill match"
_EXP_FIT_GOOD:   float = 0.70   # experience_fit_score ≥ this → fit is good
_ENGAGEMENT_HIGH:float = 0.60   # engagement_score ≥ this → "strong engagement"
_RECENCY_GOOD:   float = 0.50   # recent_activity_score ≥ this → "active"
_RISK_HIGH:      float = 0.35   # honeypot_risk ≥ this → flag a concern
_TENURE_SHORT:   float = 12.0   # avg_tenure < this → "frequent job changes"
_TENURE_IDEAL:   float = 24.0   # avg_tenure ≥ this → "stable career"


def _pct(v: float) -> str:
    """Format a [0,1] ratio as integer percent string, e.g. 0.85 → '85%'."""
    return f"{round(v * 100):.0f}%"


def _yoe_str(yoe: float) -> str:
    return f"{yoe:.1f} yrs"


def _tenure_str(months: float) -> str:
    if months < 12:
        return f"{months:.0f}mo avg tenure"
    years = months / 12.0
    return f"{years:.1f}yr avg tenure"


def generate_reasoning(
    sb: ScoreBreakdown,
    cf: CandidateFeatures,
    jd_features: JDFeatures,
) -> str:
    """
    Produce a 1–2 sentence factual explanation for a candidate's rank.

    Parameters
    ----------
    sb : ScoreBreakdown
        Scored breakdown from :func:`~scorer.score_candidate`.
    cf : CandidateFeatures
        Full feature container.
    jd_features : JDFeatures
        Parsed JD features (used for skill overlap context).

    Returns
    -------
    str
        A concise, factual explanation string.
    """
    parts_positive: list[str] = []
    parts_concern:  list[str] = []

    # ── 1. Skill signal ───────────────────────────────────────────────────
    sk = cf.skill_features
    req_match = sb.required_match
    pref_match = sb.preferred_match
    n_required  = len(jd_features.required_skills)
    n_preferred = len(jd_features.preferred_skills)

    if n_required > 0:
        matched_req_count = round(req_match * n_required)
        if req_match >= _SKILL_STRONG:
            parts_positive.append(
                f"strong JD skill match ({_pct(req_match)} of {n_required} required)"
            )
        elif req_match >= _SKILL_MODERATE:
            parts_positive.append(
                f"partial JD skill match ({matched_req_count}/{n_required} required skills)"
            )
        else:
            missing = len(sk.missing_required_skills)
            parts_concern.append(
                f"missing {missing} required skill{'s' if missing != 1 else ''}"
            )
    else:
        # No required skills in JD — report candidate breadth
        if sk.total_candidate_skills >= 8:
            parts_positive.append(f"broad skill set ({sk.total_candidate_skills} skills listed)")

    if n_preferred > 0 and pref_match >= 0.30:
        matched_pref = round(pref_match * n_preferred)
        parts_positive.append(f"{matched_pref}/{n_preferred} preferred skills")

    # ── 2. Experience signal ──────────────────────────────────────────────
    yoe  = sb.yoe
    fit  = sb.exp_fit
    ef   = cf.experience_features

    if fit >= _EXP_FIT_GOOD:
        parts_positive.append(f"{_yoe_str(yoe)} experience (good JD fit)")
    elif ef.is_underqualified:
        gap = abs(sb.exp_fit - 1.0)
        parts_concern.append(
            f"under-qualified ({_yoe_str(yoe)} vs "
            f"{jd_features.min_experience:.0f}+ yrs required)"
        )
    elif ef.is_overqualified:
        parts_positive.append(f"{_yoe_str(yoe)} experience (overqualified)")
    else:
        parts_positive.append(f"{_yoe_str(yoe)} experience")

    # ── 3. Career signal ──────────────────────────────────────────────────
    ca  = cf.career_features
    avg_t = sb.avg_tenure
    promos = sb.promotion_count

    if promos >= 2:
        parts_positive.append(f"{promos} promotion{'s' if promos > 1 else ''} detected")
    elif promos == 1:
        parts_positive.append("1 promotion detected")

    if avg_t >= _TENURE_IDEAL:
        parts_positive.append(_tenure_str(avg_t))
    elif avg_t < _TENURE_SHORT and ca.company_count >= 3:
        parts_concern.append(f"frequent job changes ({_tenure_str(avg_t)})")

    # ── 4. Engagement / signal ────────────────────────────────────────────
    eng  = sb.engagement
    ri   = sb.recruiter_int
    verif= sb.verification

    if eng >= _ENGAGEMENT_HIGH:
        parts_positive.append("strong recruiter engagement")
    elif eng >= 0.40:
        parts_positive.append("moderate engagement signals")

    if verif >= 0.67:
        parts_positive.append("verified profile")

    # ── 5. Recency / activity ─────────────────────────────────────────────
    recent = sb.recent_activity
    if recent >= _RECENCY_GOOD:
        parts_positive.append("recently active on platform")
    elif recent < 0.20:
        parts_concern.append("profile inactive for 6+ months")

    # ── 6. Risk flags ─────────────────────────────────────────────────────
    if sb.honeypot_risk >= _RISK_HIGH:
        parts_concern.append(
            f"risk flags detected (score {sb.honeypot_risk:.2f})"
        )
    elif sb.risk_flags_count > 0:
        parts_concern.append(f"{sb.risk_flags_count} minor anomaly flag(s)")

    # ── Assemble sentence ─────────────────────────────────────────────────
    # Sentence 1: positives
    if parts_positive:
        # Capitalise first part
        sentence1 = parts_positive[0][0].upper() + parts_positive[0][1:]
        if len(parts_positive) > 1:
            sentence1 += "; " + "; ".join(parts_positive[1:])
        sentence1 += "."
    else:
        sentence1 = f"Candidate with {_yoe_str(yoe)} experience."

    # Sentence 2: concerns (only if any)
    if parts_concern:
        sentence2 = "Note: " + "; ".join(parts_concern) + "."
    else:
        sentence2 = ""

    reasoning = (sentence1 + (" " + sentence2 if sentence2 else "")).strip()

    # Hard cap at 300 chars to stay CSV-safe
    if len(reasoning) > 300:
        reasoning = reasoning[:297] + "..."

    return reasoning
