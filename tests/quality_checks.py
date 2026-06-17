"""
quality_checks.py — Quality, Distribution, and Honeypot Analysis
=================================================================
Analyzes the quality of the ranked results.
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
import pandas as pd
from typing import Any

from src.ranking.ranker import RankingResult, RankedCandidate

@dataclass
class QualityMetrics:
    # Distribution
    score_min: float
    score_max: float
    score_mean: float
    score_median: float
    
    # Honeypot
    suspicious_count_in_top100: int
    top_suspicious: list[dict[str, Any]]
    
    # Reasoning
    hallucination_flags: int
    repeated_templates: int
    
    # Top 20 Analysis
    top20_stats: dict[str, float]

def _analyze_reasoning_quality(ranked: list[RankedCandidate]) -> tuple[int, int]:
    """
    Checks for potential hallucinations (e.g. missing values) and template repetition.
    """
    hallucination_flags = 0
    reasonings = [c.reasoning for c in ranked]
    
    # Check for empty or highly suspicious reasoning text
    for c in ranked:
        if not c.reasoning or "None" in c.reasoning or "NaN" in c.reasoning:
            hallucination_flags += 1
            
    # Check for exact repeated templates
    counter = collections.Counter(reasonings)
    repeated = sum(1 for text, count in counter.items() if count > 2)
    
    return hallucination_flags, repeated

def _analyze_honeypots(ranked: list[RankedCandidate]) -> tuple[int, list[dict[str, Any]]]:
    suspicious = []
    for c in ranked:
        if c.breakdown.honeypot_risk >= 0.35 or c.breakdown.risk_flags_count >= 2:
            suspicious.append({
                "candidate_id": c.candidate_id,
                "rank": c.rank,
                "risk_score": c.breakdown.honeypot_risk,
                "risk_flags": c.breakdown.risk_flags_count
            })
    return len(suspicious), suspicious

def extract_quality_metrics(result: RankingResult) -> QualityMetrics:
    if not result.ranked:
        return QualityMetrics(0,0,0,0,0,[],0,0,{})
        
    scores = [c.score for c in result.ranked]
    
    # Reasoning
    h_flags, repeated = _analyze_reasoning_quality(result.ranked)
    
    # Honeypots
    suspicious_count, top_suspicious = _analyze_honeypots(result.ranked)
    
    # Top 20 Stats
    top20 = result.ranked[:20]
    top20_stats = {
        "avg_skill_score": sum(c.breakdown.skill_score for c in top20) / len(top20),
        "avg_exp_score": sum(c.breakdown.experience_score for c in top20) / len(top20),
        "avg_career_score": sum(c.breakdown.career_score for c in top20) / len(top20),
        "avg_signal_score": sum(c.breakdown.signal_score for c in top20) / len(top20),
    }
    
    return QualityMetrics(
        score_min=min(scores),
        score_max=max(scores),
        score_mean=sum(scores) / len(scores),
        score_median=sorted(scores)[len(scores)//2],
        suspicious_count_in_top100=suspicious_count,
        top_suspicious=top_suspicious,
        hallucination_flags=h_flags,
        repeated_templates=repeated,
        top20_stats=top20_stats
    )

def export_diagnostics_json(metrics: QualityMetrics, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics.__dict__, f, indent=2)

def export_top20_csv(result: RankingResult, path: str) -> None:
    top20 = result.ranked[:20]
    rows = []
    for c in top20:
        b = c.breakdown
        rows.append({
            "candidate_id": c.candidate_id,
            "rank": c.rank,
            "score": c.score,
            "skill_score": b.skill_score,
            "exp_score": b.experience_score,
            "career_score": b.career_score,
            "signal_score": b.signal_score,
            "risk_score": b.risk_score,
            "reasoning": c.reasoning
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
