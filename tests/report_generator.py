"""
report_generator.py — Markdown Report Generator
================================================
Generates the final evaluation_report.md
"""

from __future__ import annotations

from tests.performance_checks import PerformanceMetrics
from tests.quality_checks import QualityMetrics

def generate_markdown_report(
    perf: PerformanceMetrics, 
    qual: QualityMetrics, 
    validation_errors: list[str],
    path: str
) -> None:
    
    verdict = "PASS" if not validation_errors and qual.suspicious_count_in_top100 <= 5 else "FAIL"
    
    md = f"""# Ranking Evaluation Report

## Runtime Metrics
- **Total Candidates Processed:** {perf.total_processed:,}
- **Processing Time:** {perf.elapsed_seconds:.2f}s
- **Throughput:** {perf.candidates_per_second:,.0f} candidates/sec
- **Estimated 1M Run:** {perf.estimated_1M_runtime_sec:.2f}s

## Memory Metrics
- **Peak Memory Usage:** {perf.peak_memory_mb:.2f} MB

## Top 20 Candidate Analysis
- **Avg Skill Score:** {qual.top20_stats.get('avg_skill_score', 0):.4f}
- **Avg Experience Score:** {qual.top20_stats.get('avg_exp_score', 0):.4f}
- **Avg Career Score:** {qual.top20_stats.get('avg_career_score', 0):.4f}
- **Avg Signal Score:** {qual.top20_stats.get('avg_signal_score', 0):.4f}

## Score Distribution (Top 100)
- **Max Score:** {qual.score_max:.4f}
- **Min Score:** {qual.score_min:.4f}
- **Mean Score:** {qual.score_mean:.4f}
- **Median Score:** {qual.score_median:.4f}

## Suspicious Candidate Analysis / Honeypot Risk
- **Total Suspicious in Top 100:** {qual.suspicious_count_in_top100}
"""
    if qual.top_suspicious:
        md += "### Top Suspicious Profiles:\n"
        for s in qual.top_suspicious[:5]:
            md += f"- `{s['candidate_id']}` (Rank {s['rank']}) - Risk Score: {s['risk_score']} - Flags: {s['risk_flags']}\n"

    md += f"""
## Validation Results
- **Formatting Errors:** {len(validation_errors)}
"""
    if validation_errors:
        for e in validation_errors:
            md += f"  - ❌ {e}\n"
    else:
        md += "  - ✅ All output validation checks passed.\n"

    md += f"""
## Reasoning Quality Checks
- **Potential Hallucinations:** {qual.hallucination_flags}
- **Repeated Templates:** {qual.repeated_templates}

## Recommendations Before Submission
"""
    if qual.suspicious_count_in_top100 > 0:
        md += "- ⚠️ **Tighten anomaly penalties:** Suspicious candidates are still breaking into the top 100. Consider increasing the `risk_score` weight in YAML.\n"
    if qual.top20_stats.get('avg_skill_score', 0) < 0.2:
        md += "- ⚠️ **Increase skill importance:** Top candidates have low skill match scores. Consider boosting skill weight or verifying JD extraction.\n"
    if qual.score_max < 0.6:
        md += "- 💡 **Overall scores are low:** This is typical for strict matching, but consider reviewing normalization thresholds if higher absolute scores are desired.\n"
    if not validation_errors and qual.suspicious_count_in_top100 == 0:
        md += "- ✅ Pipeline looks extremely healthy and robust.\n"

    md += f"""
## Final Verdict
**{verdict}**
"""
    
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
