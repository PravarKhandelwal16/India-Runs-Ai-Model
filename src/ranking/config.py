"""
config.py — Ranking Engine Configuration
=========================================
All scoring weights and thresholds live here.
Load from YAML with :func:`load_config`, or use :data:`DEFAULT_CONFIG` directly.

YAML schema example (ranking_config.yaml):
---------------------------------------------------------------------------
weights:
  skill:      0.35
  experience: 0.20
  career:     0.15
  signal:     0.15
  activity:   0.10
  risk:       0.05      # always subtracted

skill_weights:
  required_match:   0.55
  preferred_match:  0.20
  weighted_score:   0.25

experience_weights:
  fit_score:          0.75
  years_normalised:   0.25

career_weights:
  growth_score:   0.55
  avg_tenure:     0.25
  promotions:     0.20

signal_weights:
  engagement:         0.30
  responsiveness:     0.25
  recruiter_interest: 0.25
  verification:       0.20

activity_weights:
  recent_activity:    0.40
  completeness:       0.35
  platform_engagement:0.25

risk_weights:
  experience_anomaly: 0.30
  skill_anomaly:      0.25
  career_anomaly:     0.25
  honeypot_score:     0.20

top_n: 100
score_precision: 4
---------------------------------------------------------------------------
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


# =============================================================================
# Sub-weight dataclasses
# =============================================================================

@dataclass
class GroupWeights:
    """Top-level component weights — must sum to ≤ 1.0 (risk is subtracted)."""
    skill:      float = 0.35
    experience: float = 0.20
    career:     float = 0.15
    signal:     float = 0.15
    activity:   float = 0.10
    risk:       float = 0.05   # penalty; subtracted from final score


@dataclass
class SkillWeights:
    required_match:   float = 0.55
    preferred_match:  float = 0.20
    weighted_score:   float = 0.25


@dataclass
class ExperienceWeights:
    fit_score:        float = 0.75
    years_normalised: float = 0.25


@dataclass
class CareerWeights:
    growth_score: float = 0.55
    avg_tenure:   float = 0.25
    promotions:   float = 0.20


@dataclass
class SignalWeights:
    engagement:          float = 0.30
    responsiveness:      float = 0.25
    recruiter_interest:  float = 0.25
    verification:        float = 0.20


@dataclass
class ActivityWeights:
    recent_activity:     float = 0.40
    completeness:        float = 0.35
    platform_engagement: float = 0.25


@dataclass
class RiskWeights:
    experience_anomaly: float = 0.30
    skill_anomaly:      float = 0.25
    career_anomaly:     float = 0.25
    honeypot_score:     float = 0.20


@dataclass
class RankingConfig:
    """Complete ranking configuration."""
    group:      GroupWeights    = field(default_factory=GroupWeights)
    skill:      SkillWeights    = field(default_factory=SkillWeights)
    experience: ExperienceWeights = field(default_factory=ExperienceWeights)
    career:     CareerWeights   = field(default_factory=CareerWeights)
    signal:     SignalWeights   = field(default_factory=SignalWeights)
    activity:   ActivityWeights = field(default_factory=ActivityWeights)
    risk:       RiskWeights     = field(default_factory=RiskWeights)

    # Output settings
    top_n:           int   = 100
    score_precision: int   = 4
    min_score:       float = 0.0
    max_score:       float = 1.0


# ─── Singleton default ─────────────────────────────────────────────────────────
DEFAULT_CONFIG = RankingConfig()


# =============================================================================
# YAML loader
# =============================================================================

def load_config(yaml_path: str | Path) -> RankingConfig:
    """
    Load a :class:`RankingConfig` from a YAML file.

    Unknown keys are silently ignored.  Missing keys fall back to defaults.
    Requires PyYAML (``pip install pyyaml``).

    Parameters
    ----------
    yaml_path : str | Path
        Path to the YAML configuration file.

    Returns
    -------
    RankingConfig
        Populated config object.
    """
    try:
        import yaml  # type: ignore
    except ImportError:
        log.warning("PyYAML not installed — using DEFAULT_CONFIG.")
        return DEFAULT_CONFIG

    path = Path(yaml_path)
    if not path.exists():
        log.warning("Config file not found: %s — using DEFAULT_CONFIG.", path)
        return DEFAULT_CONFIG

    with open(path, encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    def _pick(d: dict, key: str, default: float) -> float:
        return float(d.get(key, default))

    g = raw.get("weights", {})
    group = GroupWeights(
        skill      = _pick(g, "skill",      DEFAULT_CONFIG.group.skill),
        experience = _pick(g, "experience", DEFAULT_CONFIG.group.experience),
        career     = _pick(g, "career",     DEFAULT_CONFIG.group.career),
        signal     = _pick(g, "signal",     DEFAULT_CONFIG.group.signal),
        activity   = _pick(g, "activity",   DEFAULT_CONFIG.group.activity),
        risk       = _pick(g, "risk",       DEFAULT_CONFIG.group.risk),
    )
    sk = raw.get("skill_weights", {})
    skill = SkillWeights(
        required_match  = _pick(sk, "required_match",  DEFAULT_CONFIG.skill.required_match),
        preferred_match = _pick(sk, "preferred_match", DEFAULT_CONFIG.skill.preferred_match),
        weighted_score  = _pick(sk, "weighted_score",  DEFAULT_CONFIG.skill.weighted_score),
    )
    ex = raw.get("experience_weights", {})
    experience = ExperienceWeights(
        fit_score       = _pick(ex, "fit_score",       DEFAULT_CONFIG.experience.fit_score),
        years_normalised= _pick(ex, "years_normalised",DEFAULT_CONFIG.experience.years_normalised),
    )
    ca = raw.get("career_weights", {})
    career = CareerWeights(
        growth_score = _pick(ca, "growth_score", DEFAULT_CONFIG.career.growth_score),
        avg_tenure   = _pick(ca, "avg_tenure",   DEFAULT_CONFIG.career.avg_tenure),
        promotions   = _pick(ca, "promotions",   DEFAULT_CONFIG.career.promotions),
    )
    si = raw.get("signal_weights", {})
    signal = SignalWeights(
        engagement         = _pick(si, "engagement",         DEFAULT_CONFIG.signal.engagement),
        responsiveness     = _pick(si, "responsiveness",     DEFAULT_CONFIG.signal.responsiveness),
        recruiter_interest = _pick(si, "recruiter_interest", DEFAULT_CONFIG.signal.recruiter_interest),
        verification       = _pick(si, "verification",       DEFAULT_CONFIG.signal.verification),
    )
    ac = raw.get("activity_weights", {})
    activity = ActivityWeights(
        recent_activity     = _pick(ac, "recent_activity",     DEFAULT_CONFIG.activity.recent_activity),
        completeness        = _pick(ac, "completeness",        DEFAULT_CONFIG.activity.completeness),
        platform_engagement = _pick(ac, "platform_engagement", DEFAULT_CONFIG.activity.platform_engagement),
    )
    ri = raw.get("risk_weights", {})
    risk = RiskWeights(
        experience_anomaly = _pick(ri, "experience_anomaly", DEFAULT_CONFIG.risk.experience_anomaly),
        skill_anomaly      = _pick(ri, "skill_anomaly",      DEFAULT_CONFIG.risk.skill_anomaly),
        career_anomaly     = _pick(ri, "career_anomaly",     DEFAULT_CONFIG.risk.career_anomaly),
        honeypot_score     = _pick(ri, "honeypot_score",     DEFAULT_CONFIG.risk.honeypot_score),
    )

    cfg = RankingConfig(
        group      = group,
        skill      = skill,
        experience = experience,
        career     = career,
        signal     = signal,
        activity   = activity,
        risk       = risk,
        top_n           = int(raw.get("top_n", DEFAULT_CONFIG.top_n)),
        score_precision = int(raw.get("score_precision", DEFAULT_CONFIG.score_precision)),
    )
    log.info("Loaded ranking config from %s", path)
    return cfg
