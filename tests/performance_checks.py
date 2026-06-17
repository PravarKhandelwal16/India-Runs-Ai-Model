"""
performance_checks.py — Performance and Memory Measurement
===========================================================
Measures runtime performance and memory utilization of the ranking pipeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.ranking.ranker import RankingResult

@dataclass
class PerformanceMetrics:
    total_processed: int
    total_errors: int
    elapsed_seconds: float
    candidates_per_second: float
    peak_memory_mb: float
    estimated_1M_runtime_sec: float

def extract_performance_metrics(
    result: RankingResult,
    peak_memory_bytes: int
) -> PerformanceMetrics:
    """
    Extract and calculate performance metrics from the ranking run and memory profiler.
    """
    elapsed = max(result.elapsed_seconds, 0.001)
    cps = result.total_processed / elapsed
    peak_mb = peak_memory_bytes / (1024 * 1024)
    
    # Estimate for 1 Million candidates
    est_1m = (1_000_000 / result.total_processed) * elapsed if result.total_processed > 0 else 0.0
    
    return PerformanceMetrics(
        total_processed=result.total_processed,
        total_errors=result.total_errors,
        elapsed_seconds=round(elapsed, 2),
        candidates_per_second=round(cps, 2),
        peak_memory_mb=round(peak_mb, 2),
        estimated_1M_runtime_sec=round(est_1m, 2),
    )

def export_performance_json(metrics: PerformanceMetrics, path: str) -> None:
    """Export performance metrics to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics.__dict__, f, indent=2)
