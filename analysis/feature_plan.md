# Feature Engineering Plan
_India Runs Hackathon — Candidate Ranking System_
_Generated from 100,000-candidate profiling run_

---

## Overview

The feature layer converts raw candidate JSONL records and a free-text Job Description into a **49-dimensional numeric vector** suitable for any ranking model (LambdaMART, XGBoost, linear scorer, etc.).

All features are produced in a single CPU pass with **<1ms per candidate**.

---

## Feature Groups

### 1. Skill Features (8 features)
> **Source:** `skills[]` array + JD required/preferred skill lists

| Feature Name | Description | Range |
|---|---|---|
| `required_skill_match_ratio` | Fraction of JD's required skills present in candidate profile | [0, 1] |
| `preferred_skill_match_ratio` | Fraction of JD's preferred skills present in candidate profile | [0, 1] |
| `skill_overlap_count` | Raw count of JD skills (req+pref) matched | [0, N] |
| `missing_required_skills__count` | Number of required JD skills the candidate lacks | [0, N] |
| `weighted_skill_score` | Proficiency-weighted match (expert=1.0, beginner=0.25); required skills count 2× | [0, 1] |
| `total_candidate_skills` | Breadth — total number of skills listed | [0, ∞] |
| `avg_endorsements` | Mean endorsement count across all skills (social proof) | [0, ∞] |
| `avg_skill_duration_months` | Mean months of experience per skill | [0, ∞] |

### 2. Experience Features (6 features)
> **Source:** `profile.years_of_experience` + JD `min_experience`

| Feature Name | Description | Range |
|---|---|---|
| `years_experience` | Raw YOE from profile | [0, 50] |
| `experience_gap` | `candidate_yoe - jd_min_exp` (negative = under-qualified) | (-∞, +∞) |
| `experience_fit_score` | Soft fit score: peaks at 1.0 when exactly meeting JD req; penalises under > over | [0, 1] |
| `is_overqualified` | 1 if YOE exceeds JD max_experience | {0, 1} |
| `is_underqualified` | 1 if YOE < JD min_experience | {0, 1} |
| `exp_z_score` | Population z-score vs. 100K dataset (μ=7.17, σ=3.82) | (-∞, +∞) |

### 3. Career Features (8 features)
> **Source:** `career_history[]`

| Feature Name | Description | Range |
|---|---|---|
| `company_count` | Number of distinct employers | [1, 10] |
| `avg_tenure_months` | Mean role duration in months | [0, ∞] |
| `role_changes` | Number of title transitions in career | [0, 10] |
| `promotion_count` | Same-company roles where seniority score increased | [0, 10] |
| `career_growth_score` | Composite: 45% promotion rate + 35% tenure stability + 20% industry breadth | [0, 1] |
| `has_current_role` | 1 if candidate has an active role | {0, 1} |
| `current_tenure_months` | Months in current role (freshness proxy) | [0, ∞] |
| `industry_diversity` | Number of distinct industries worked in | [1, ∞] |

### 4. Signal Features (13 features)
> **Source:** `redrob_signals.*` — z-score normalised via sigmoid; population stats from 100K run

| Feature Name | Description | Range |
|---|---|---|
| `engagement_score` | Composite: applications_30d + recruiter_response_rate + interview_completion_rate | [0, 1] |
| `responsiveness_score` | Composite: response_time_hours (inverted) + recruiter_response_rate | [0, 1] |
| `stability_score` | Composite: notice_period (inverted) + offer_acceptance_rate + linkedin_connected | [0, 1] |
| `recruiter_interest_score` | Composite: profile_views + search_appearances + saves_30d | [0, 1] |
| `verification_score` | Mean of verified_email + verified_phone + linkedin_connected | [0, 1] |
| `open_to_work` | open_to_work_flag cast to float | {0, 1} |
| `willing_to_relocate` | willing_to_relocate cast to float | {0, 1} |
| `raw_github_score` | github_activity_score (raw; -1 = no GitHub) | [-1, 100] |
| `raw_response_rate` | recruiter_response_rate (raw) | [0, 1] |
| `raw_interview_completion` | interview_completion_rate (raw) | [0, 1] |
| `raw_offer_acceptance` | offer_acceptance_rate (raw; -1 = no offer history) | [-1, 1] |
| `raw_notice_period_days` | notice_period_days (raw) | [0, 180] |
| `raw_connection_count` | connection_count (raw) | [0, ∞] |

### 5. Activity Features (7 features)
> **Source:** `redrob_signals.last_active_date`, `profile_completeness_score`, assessments

| Feature Name | Description | Range |
|---|---|---|
| `recent_activity_score` | exp(-days_since_active / 90); 1.0=today, 0.37=90d ago | [0, 1] |
| `profile_completeness_score` | Sigmoid-normalised profile_completeness_score | [0, 1] |
| `platform_engagement_score` | Composite: applications + views + saves (normalised) | [0, 1] |
| `assessment_score_avg` | Mean of skill_assessment_scores (0–100 scale, raw) | [0, 100] |
| `assessment_coverage` | Fraction of listed skills that have an assessment score | [0, 1] |
| `days_since_last_active` | Calendar days since last_active_date | [0, ∞] |
| `days_since_signup` | Calendar days since signup_date (tenure on platform) | [0, ∞] |

### 6. Risk Features (6 features)
> **Source:** Cross-field consistency checks

| Feature Name | Description | Range |
|---|---|---|
| `honeypot_risk_score` | Weighted composite of all anomaly scores | [0, 1] |
| `experience_anomaly` | Detects impossible YOE vs. career timeline | [0, 1] |
| `skill_anomaly` | Detects excessive skill count / expert-with-no-evidence | [0, 1] |
| `career_anomaly` | Detects negative durations, excessive short tenures, overlaps | [0, 1] |
| `title_anomaly` | Detects seniority/experience mismatch in current title | [0, 1] |
| `signal_anomaly` | Detects implausible signal combinations | [0, 1] |

---

## Top 15 Most Important Features

Ranked by estimated discriminative power for an ML-for-hire ranking task
(based on signal variance, JD-alignment relevance, and domain expertise):

| Rank | Feature | Why It Matters |
|------|---------|----------------|
| 1 | `skill__weighted_skill_score` | Accounts for both presence AND proficiency depth of JD skills — the single best JD-alignment signal |
| 2 | `skill__required_skill_match_ratio` | Direct binary overlap with must-have JD requirements |
| 3 | `experience__experience_fit_score` | Soft scoring around JD experience band (avoids cliff-edge |
| 4 | `activity__recent_activity_score` | Recency decay — stale profiles are high ghosting risk |
| 5 | `signal__engagement_score` | Composite recruiter-interaction quality — predicts actual response |
| 6 | `risk__honeypot_risk_score` | Negative signal — eliminates fabricated profiles early |
| 7 | `career__career_growth_score` | Promotion trajectory — signals ambition and retention potential |
| 8 | `signal__recruiter_interest_score` | Platform "wisdom of crowds" — prior recruiter interest is predictive |
| 9 | `signal__raw_github_score` | Objective, externally verifiable technical activity (for dev roles) |
| 10 | `activity__assessment_score_avg` | Verified competency — not self-reported |
| 11 | `signal__responsiveness_score` | Predicts drop-off in the hiring funnel |
| 12 | `signal__verification_score` | Profile integrity (email/phone/LinkedIn verified) |
| 13 | `career__avg_tenure_months` | Retention signal — short tenure history = flight risk |
| 14 | `experience__years_experience` | Raw YOE for direct threshold filtering |
| 15 | `skill__preferred_skill_match_ratio` | Preferred skills separate strong from very strong matches |

---

## Ignored / Excluded Features

| Feature / Field | Reason |
|----------------|--------|
| `profile.anonymized_name` | PII; no signal for ranking |
| `profile.headline` / `profile.summary` | Free text — not vectorised in this layer; reserved for future NLP layer |
| `education[].grade` | Highly inconsistent format (GPA vs %, grade letters); low reliability |
| `education[].institution` | Would require external tier DB to normalise; `tier` field used instead |
| `career_history[].description` | Free text — not vectorised in this layer |
| `certifications[].name` | Domain-specific; no general ranking impact without JD alignment |
| `languages[].language` | Insufficient variance for general ranking (most list English) |
| `redrob_signals.preferred_work_mode` | Categorical — requires JD work-mode field to be useful; not extracted from JD yet |
| `redrob_signals.expected_salary_range_inr_lpa` | Requires JD budget field; not always available |
| `redrob_signals.skill_assessment_scores` (individual) | Dict of variable size; summarised as `assessment_score_avg` instead |

---

## Expected Scoring Impact

### Score formula (example linear ranker weight guidance)

```
final_score = (
    0.30 * skill__weighted_skill_score
  + 0.20 * experience__experience_fit_score
  + 0.15 * signal__engagement_score
  + 0.10 * activity__recent_activity_score
  + 0.10 * career__career_growth_score
  + 0.10 * signal__recruiter_interest_score
  + 0.05 * activity__assessment_score_avg_norm
  - 0.15 * risk__honeypot_risk_score     ← negative
)
```

> These are **starting weights** for a linear ranker. Use LambdaMART / XGBoost
> with LTR (Learning to Rank) loss and labelled data to learn optimal weights.

### Expected score ranges by candidate archetype

| Archetype | Expected Score Range |
|-----------|---------------------|
| Perfect match (all required skills, right YOE, active) | 0.75 – 0.95 |
| Strong match (most required skills, slightly over/under YOE) | 0.55 – 0.75 |
| Partial match (some skills, wrong seniority) | 0.30 – 0.55 |
| Weak match (few relevant skills, inactive) | 0.10 – 0.30 |
| Flagged honeypot (risk score ≥ 0.40) | Penalised → < 0.20 |

---

## Implementation Notes

- **No external ML libraries** required for feature extraction — only Python stdlib + pandas.
- **Z-score normalisers** are hardcoded from the 100K profiling run (`outputs/signal_stats.csv`). Re-run `profile_dataset.py` on updated data to refresh.
- All field paths are centralised in `FIELD` dicts within each module — **no hardcoded strings** in logic.
- Each module's extractor function is independently testable (zero side effects).
- Risk weights live in `RISK_WEIGHTS` dict in `risk_features.py` — tunable without code changes.
- `FEATURE_COLUMNS` in `feature_builder.py` defines the canonical vector order for downstream models.
