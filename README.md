# India Runs Hackathon: Candidate Ranking Pipeline

## Project Overview

This repository contains a high-performance, CPU-only candidate ranking pipeline designed for the India Runs Hackathon. The system parses 100,000+ candidate profiles in JSONL format, compares them against a Job Description (JD), applies sophisticated feature engineering, rigorously penalizes honeypots, and extracts the top 100 candidates with an overall processing throughput of **~3,500 candidates per second**.

## Architecture

```text
                  [ candidates.jsonl ]     [ job_description.md ]
                            │                        │
                            ▼                        ▼
┌──────────────────────────────────────────────────────────────┐
│                      run_ranker.py                           │
│                                                              │
│  1. Extract JD Features                                      │
│  2. Stream Candidate Profiles (O(1) Memory)                  │
│  3. Build Feature Dataclasses:                               │
│     ├─ SkillFeatures (JD Overlap)                            │
│     ├─ ExperienceFeatures (Fit Score)                        │
│     ├─ CareerFeatures (Tenure, Promotions)                   │
│     ├─ SignalFeatures (RedRob Behavioral Signals)            │
│     └─ RiskFeatures (Honeypot Detection)                     │
│                                                              │
│  4. Scorer: Final Score Calculation                          │
│     final_score = (0.35*skill + 0.20*exp + 0.15*career       │
│                    + 0.15*signal + 0.10*activity) - 0.20*risk│
│                                                              │
│  5. Min-Heap Ranker (Keeps Top 100 dynamically)              │
│                                                              │
│  6. Reasoning Generator (Creates human-readable summaries)   │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
                   [ submission.csv ]
```

## Core Modules

### 1. Feature Engineering
We normalize all features to a `[0, 1]` scale to enable highly predictable, weighted scoring.
- **Experience Match:** Uses a Gaussian decay to reward candidates hitting the "sweet spot" of the JD requirements while gently penalizing overqualified and severely penalizing underqualified candidates.
- **Career Stability:** Rewards regular promotions and ideal 2-4 year tenures, while penalizing job-hoppers (<1 yr avg) and stagnation (>6 yr avg).

### 2. Behavioral Signal Processing
Integrates RedRob behavioral signals:
- Z-scores platform activity metrics against global population benchmarks.
- Incorporates recruiter interest and profile completeness into the final activity score.

### 3. Honeypot Detection (Risk Features)
A severe hard-filter system designed to catch synthetic profiles:
- **Timeline Violations:** Catches candidates who claim 15 years of experience but whose earliest chronological date implies they are too young.
- **Velocity Scrutiny:** Flags candidates who report >4 roles at a single company with impossibly short overlapping tenures.
- **Skill Spam:** Heavily penalizes claiming `Expert` status across 40+ unrelated skills without matching duration or endorsements.
- **Hard Filter:** Any candidate scoring `> 0.7` in honeypot risk or triggering `≥ 3` flags receives an immediate internal score of `0.0` and is permanently evicted from the Top 100 heap.

### 4. Scoring Formula
Scores are dynamically computed using `config.py`. The baseline winning configuration used is:
```yaml
group:
  skill: 0.35
  experience: 0.20
  career: 0.15
  signal: 0.15
  activity: 0.10
  risk: 0.20
```

### 5. Runtime Performance
- **Throughput:** ~3,500 candidates/sec
- **Peak Memory:** ~1.4 MB (O(1) streaming complexity)
- **Time to Rank 100k:** ~28-30 seconds

---

## Project Structure

```text
project/
├── data/                      # Input datasets (not committed)
├── src/
│   ├── features/              # Feature extraction logic
│   └── ranking/               # Scoring, min-heap sorting, reasoning
├── tests/                     # Evaluation framework and regression tests
├── outputs/                   # Generated submission.csv
├── config/                    # Additional configurations
├── run_ranker.py              # Main CLI Entry Point
├── submission_metadata.yaml   # Hackathon Metadata
└── requirements.txt           # Python dependencies
```

## Installation

Requires Python 3.10+

```bash
# Optional: Create a virtual environment
python -m venv venv
source venv/bin/activate  # Or `venv\Scripts\activate` on Windows

# Install requirements
pip install -r requirements.txt
```

## Reproduction Steps

To generate the exact `submission.csv` for the hackathon:

```bash
python run_ranker.py \
 --candidates data/candidates.jsonl \
 --jd data/job_description.md \
 --out submission.csv
```

*(Note: Provide the correct paths to your local JSONL file and JD).*

To run the full regression evaluation framework:

```bash
python tests/run_evaluation.py \
 --candidates data/candidates.jsonl \
 --jd data/job_description.md \
 --submission submission.csv
```
