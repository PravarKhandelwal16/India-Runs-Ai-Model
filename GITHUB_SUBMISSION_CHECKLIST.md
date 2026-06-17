# GitHub Submission Checklist

## Files Included
- `README.md` (Project Overview & Instructions)
- `requirements.txt` (Dependencies)
- `submission_metadata.yaml` (Hackathon Entry Info)
- `.gitignore` (Clean repo rules)
- `run_ranker.py` (CLI Pipeline Entry)
- `src/` (Core Logic: Features & Ranking)
- `tests/` (Evaluation Framework)
- `analysis/feature_plan.md` (Architecture Documentation)
- `outputs/sample_submission.csv` (Optional reference output)

## Files Excluded
- ❌ All `.venv` and `venv` directories
- ❌ `__pycache__` and compiled `.pyc` files
- ❌ `.pytest_cache`, `.mypy_cache`, `.idea`, `.vscode`
- ❌ Heavy datasets (`data/*`, `.jsonl`, `.gz`)
- ❌ Generated testing CSVs, logs, and JSON metrics
- ❌ Unused YAML experiment files (`experiment_a.yaml`, `audit.py`)

## Status
- **Repo Size Estimate:** ~150 KB
- **Reproducibility Status:** PASS (Single command execution works universally)
- **Secrets:** NONE (No API keys or sensitive env vars used in this CPU pipeline)

**Submission Readiness:** 100% READY
