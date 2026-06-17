"""
candidate_features.py — Candidate Skill, Experience & Career Feature Extraction
=================================================================================
Converts raw candidate profile dict → typed feature dataclasses.

All features are unit-normalised to [0, 1] or z-scored where noted so that
downstream rankers can combine them without scale assumptions.

Public functions
----------------
    extract_skill_features(candidate, jd_features)   → SkillFeatures
    extract_experience_features(candidate, jd_features) → ExperienceFeatures
    extract_career_features(candidate)               → CareerFeatures
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from .jd_features import JDFeatures

log = logging.getLogger(__name__)

# ─── Schema field mappings ─────────────────────────────────────────────────────
# All candidate field paths are defined here — no hardcoded strings elsewhere.
FIELD = {
    # profile.*
    "years_of_experience":  ("profile", "years_of_experience"),
    "current_title":        ("profile", "current_title"),
    "current_company":      ("profile", "current_company"),
    "country":              ("profile", "country"),
    "location":             ("profile", "location"),
    # skills list keys
    "skill_name":           "name",
    "skill_proficiency":    "proficiency",
    "skill_endorsements":   "endorsements",
    "skill_duration_months":"duration_months",
    # career_history keys
    "career_company":       "company",
    "career_title":         "title",
    "career_start":         "start_date",
    "career_end":           "end_date",
    "career_duration":      "duration_months",
    "career_is_current":    "is_current",
}

# Proficiency levels → numeric weight
PROFICIENCY_WEIGHT: dict[str, float] = {
    "beginner":     0.25,
    "intermediate": 0.60,
    "advanced":     0.85,
    "expert":       1.00,
}

# Population baselines from outputs/experience_stats.csv & career_stats.csv
# Used for soft normalisation (not z-score — that's done in signal_features.py)
POP_EXP_MEAN:   float = 7.17
POP_EXP_STD:    float = 3.82
POP_TENURE_MEAN: float = 28.36   # months
POP_TENURE_STD:  float = 7.82    # months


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


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def _months_between(start: date, end: date | None) -> float:
    end = end or date.today()
    delta_days = (end - start).days
    return max(0.0, delta_days / 30.44)


# =============================================================================
# Skill Features
# =============================================================================

@dataclass
class SkillFeatures:
    """
    JD-relative skill overlap metrics.

    All ratio fields are in [0, 1].
    """
    required_skill_match_ratio:  float       = 0.0   # % of required JD skills matched
    preferred_skill_match_ratio: float       = 0.0   # % of preferred JD skills matched
    skill_overlap_count:         int         = 0     # # of JD skills matched (required+preferred)
    missing_required_skills:     list[str]   = field(default_factory=list)
    # Proficiency-weighted match score (accounts for depth, not just presence)
    weighted_skill_score:        float       = 0.0   # in [0, 1]
    # Breadth signal
    total_candidate_skills:      int         = 0
    # Assessment quality
    avg_endorsements:            float       = 0.0
    avg_skill_duration_months:   float       = 0.0


def extract_skill_features(
    candidate: dict[str, Any],
    jd_features: JDFeatures,
) -> SkillFeatures:
    """
    Compute skill-overlap features between a candidate and a parsed JD.

    Parameters
    ----------
    candidate : dict
        Raw candidate record from the JSONL dataset.
    jd_features : JDFeatures
        Pre-parsed JD feature object.

    Returns
    -------
    SkillFeatures
    """
    raw_skills: list[dict] = candidate.get("skills", []) or []

    # Build candidate skill lookup: skill_name_lower → best proficiency weight
    cand_skill_weights: dict[str, float] = {}
    endorsement_totals: list[float] = []
    duration_totals: list[float] = []

    for sk in raw_skills:
        name_raw = sk.get(FIELD["skill_name"], "") or ""
        name_low = name_raw.lower().strip()
        if not name_low:
            continue
        prof   = sk.get(FIELD["skill_proficiency"], "beginner") or "beginner"
        weight = PROFICIENCY_WEIGHT.get(prof.lower(), 0.25)
        end    = float(sk.get(FIELD["skill_endorsements"], 0) or 0)
        dur    = float(sk.get(FIELD["skill_duration_months"], 0) or 0)

        # Keep the highest proficiency if skill appears more than once
        cand_skill_weights[name_low] = max(cand_skill_weights.get(name_low, 0.0), weight)
        endorsement_totals.append(end)
        duration_totals.append(dur)

    total_cand_skills = len(cand_skill_weights)

    # ── Required skill matching ────────────────────────────────────────────
    req_set   = jd_features.required_skill_set   # frozenset of lowercased names
    pref_set  = jd_features.preferred_skill_set

    matched_req:  list[str] = []
    missing_req:  list[str] = []
    matched_pref: list[str] = []

    req_weighted_score  = 0.0
    pref_weighted_score = 0.0

    for skill_low in req_set:
        if skill_low in cand_skill_weights:
            matched_req.append(skill_low)
            req_weighted_score += cand_skill_weights[skill_low]
        else:
            missing_req.append(skill_low)

    for skill_low in pref_set:
        if skill_low in cand_skill_weights:
            matched_pref.append(skill_low)
            pref_weighted_score += cand_skill_weights[skill_low]

    n_req  = len(req_set)  if req_set  else 1
    n_pref = len(pref_set) if pref_set else 1

    req_ratio  = len(matched_req)  / n_req
    pref_ratio = len(matched_pref) / n_pref

    # Combined weighted score (required skills count 2×)
    total_max_weight = 2 * n_req + n_pref
    weighted_score   = (2 * req_weighted_score + pref_weighted_score) / total_max_weight

    return SkillFeatures(
        required_skill_match_ratio  = _clamp(req_ratio),
        preferred_skill_match_ratio = _clamp(pref_ratio),
        skill_overlap_count         = len(matched_req) + len(matched_pref),
        missing_required_skills     = missing_req,
        weighted_skill_score        = _clamp(weighted_score),
        total_candidate_skills      = total_cand_skills,
        avg_endorsements            = (
            sum(endorsement_totals) / len(endorsement_totals)
            if endorsement_totals else 0.0
        ),
        avg_skill_duration_months   = (
            sum(duration_totals) / len(duration_totals)
            if duration_totals else 0.0
        ),
    )


# =============================================================================
# Experience Features
# =============================================================================

@dataclass
class ExperienceFeatures:
    """Years-of-experience features relative to the JD requirement."""
    years_experience:    float = 0.0   # raw value from profile
    experience_gap:      float = 0.0   # candidate_yoe - jd_min_exp (can be negative)
    experience_fit_score: float = 0.0  # [0, 1]; penalises both under- and over-experience
    is_overqualified:    bool  = False
    is_underqualified:   bool  = False
    exp_z_score:         float = 0.0   # population z-score


def extract_experience_features(
    candidate: dict[str, Any],
    jd_features: JDFeatures,
) -> ExperienceFeatures:
    """
    Compute experience features for a candidate vs. a JD.

    Scoring notes
    -------------
    * `experience_fit_score` peaks at 1.0 when candidate exactly meets
      `jd.min_experience`, decays gently for over-qualification and sharply
      for under-qualification.
    * Population z-score uses POP_EXP_MEAN / POP_EXP_STD from profiling run.
    """
    raw_yoe: float | None = _safe_get(
        candidate, *FIELD["years_of_experience"], default=None
    )
    if raw_yoe is None:
        log.debug("Candidate %s missing years_of_experience.",
                  candidate.get("candidate_id", "?"))
        return ExperienceFeatures()

    yoe = float(raw_yoe)
    min_exp = jd_features.min_experience
    max_exp = jd_features.max_experience

    gap = yoe - min_exp

    # Fit score: sigmoid-like curve
    if gap < 0:
        # Under-qualified: harder penalty
        fit = math.exp(gap)          # drops fast: e^-1≈0.37, e^-3≈0.05
        is_under = True
        is_over  = False
    elif max_exp is not None and yoe > max_exp:
        # Over-qualified: soft penalty
        over_gap = yoe - max_exp
        fit = math.exp(-0.15 * over_gap)
        is_under = False
        is_over  = True
    else:
        # In the sweet spot
        fit = 1.0 - 0.02 * max(0.0, gap)   # tiny linear decay for very senior
        fit = max(0.5, fit)                  # floor at 0.5 when in-range
        is_under = False
        is_over  = False

    z = (yoe - POP_EXP_MEAN) / POP_EXP_STD if POP_EXP_STD else 0.0

    return ExperienceFeatures(
        years_experience    = yoe,
        experience_gap      = round(gap, 3),
        experience_fit_score= _clamp(round(fit, 4)),
        is_overqualified    = is_over,
        is_underqualified   = is_under,
        exp_z_score         = round(z, 4),
    )


# =============================================================================
# Career Features
# =============================================================================

@dataclass
class CareerFeatures:
    """Career trajectory & stability metrics."""
    company_count:        int   = 0
    avg_tenure_months:    float = 0.0
    role_changes:         int   = 0
    promotion_count:      int   = 0    # inferred: same company, title changed
    career_growth_score:  float = 0.0  # composite [0, 1]
    has_current_role:     bool  = False
    current_tenure_months: float = 0.0
    industry_diversity:   int   = 0    # distinct industries worked in


# ─── Seniority order for promotion detection ─────────────────────────────────
_SENIORITY_TOKENS: list[str] = [
    "intern", "trainee", "junior", "associate", "analyst", "specialist",
    "consultant", "engineer", "developer", "manager", "senior", "lead",
    "principal", "staff", "head", "director", "vp", "cto", "ceo", "chief",
]

def _seniority_score(title: str) -> int:
    """Return an approximate seniority rank (higher = more senior)."""
    t = title.lower()
    for i, token in enumerate(_SENIORITY_TOKENS):
        if token in t:
            return i
    return 3  # default: assume mid-level if unrecognised


def extract_career_features(candidate: dict[str, Any]) -> CareerFeatures:
    """
    Derive career stability and growth features from career_history.

    Promotion heuristics
    --------------------
    * A promotion is counted when consecutive roles at the *same company*
      show a rising seniority score.
    """
    career: list[dict] = candidate.get("career_history", []) or []
    if not career:
        return CareerFeatures()

    # Sort by start_date ascending (earliest first)
    def _sort_key(r: dict) -> str:
        return r.get(FIELD["career_start"]) or "1900-01-01"

    career_sorted = sorted(career, key=_sort_key)

    # ── Unique companies ───────────────────────────────────────────────────
    companies: list[str] = [
        (r.get(FIELD["career_company"]) or "").strip().lower()
        for r in career_sorted
        if (r.get(FIELD["career_company"]) or "").strip()
    ]
    unique_companies = len(set(companies))

    # ── Tenures ────────────────────────────────────────────────────────────
    tenures: list[float] = []
    for r in career_sorted:
        raw_dur = r.get(FIELD["career_duration"])
        if raw_dur is not None:
            dur = float(raw_dur)
            if dur >= 0:
                tenures.append(dur)

    avg_tenure = sum(tenures) / len(tenures) if tenures else 0.0

    # ── Current role ───────────────────────────────────────────────────────
    current_roles = [r for r in career_sorted if r.get(FIELD["career_is_current"])]
    has_current   = bool(current_roles)
    current_tenure = 0.0
    if current_roles:
        cr = current_roles[-1]
        sd = _parse_date(cr.get(FIELD["career_start"]))
        current_tenure = _months_between(sd, None) if sd else 0.0

    # ── Role changes (title transitions) ──────────────────────────────────
    titles_seq: list[str] = [
        (r.get(FIELD["career_title"]) or "").strip().lower()
        for r in career_sorted
    ]
    role_changes = sum(
        1 for i in range(1, len(titles_seq))
        if titles_seq[i] != titles_seq[i - 1]
    )

    # ── Promotions ─────────────────────────────────────────────────────────
    promotions = 0
    for i in range(1, len(career_sorted)):
        prev = career_sorted[i - 1]
        curr = career_sorted[i]
        prev_company = (prev.get(FIELD["career_company"]) or "").lower()
        curr_company = (curr.get(FIELD["career_company"]) or "").lower()
        if prev_company == curr_company:
            prev_seniority = _seniority_score(prev.get(FIELD["career_title"]) or "")
            curr_seniority = _seniority_score(curr.get(FIELD["career_title"]) or "")
            if curr_seniority > prev_seniority:
                promotions += 1

    # ── Industry diversity ─────────────────────────────────────────────────
    industries = {
        (r.get("industry") or "").strip().lower()
        for r in career_sorted
        if (r.get("industry") or "").strip()
    }
    industry_div = len(industries)

    # ── Career growth score ────────────────────────────────────────────────
    # Composite of:
    #   - promotion rate (promotions / max(companies, 1))
    #   - tenure stability: prefer ~24-48mo avg tenure
    #   - breadth: industry diversity (capped at 3)
    promo_rate     = min(1.0, promotions / max(unique_companies, 1))
    tenure_penalty = abs(avg_tenure - 30.0) / 60.0     # ideal=30 months
    tenure_score   = _clamp(1.0 - tenure_penalty)
    breadth_score  = min(1.0, (industry_div - 1) / 4.0) if industry_div > 1 else 0.0

    growth_score = _clamp(
        0.45 * promo_rate + 0.35 * tenure_score + 0.20 * breadth_score
    )

    return CareerFeatures(
        company_count        = unique_companies,
        avg_tenure_months    = round(avg_tenure, 2),
        role_changes         = role_changes,
        promotion_count      = promotions,
        career_growth_score  = round(growth_score, 4),
        has_current_role     = has_current,
        current_tenure_months= round(current_tenure, 2),
        industry_diversity   = industry_div,
    )
