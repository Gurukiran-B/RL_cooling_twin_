# Repository Audit & Deployment Readiness (`rl_cooling_twin`)

**Date:** 2026-12-27
**Target:** Hugging Face Spaces (Streamlit SDK, Python 3.12) and local execution
**Constraints honored:** No retraining, no physics/reward/obs/action edits, `rl/models/final_model.zip` weights untouched (`sha256` prefix `0402a925aeb27b3f`), no git push/publish/remote changes.

## Checklist (Phases 1–5)

| # | Item | Result | Notes |
|---|---|---|---|
| 1 | Repo map & unused/empty folders removed/documented | PASS | Removed `carbon/carbon_engine.py`, `evaluation/compare_results.py`, `main.py`, `mqtt/mqtt_bridge.py` and empty dirs `backend/`, `frontend/`, `mqtt/`, `carbon/`; `evaluation/plots/` did not exist. Documented as future work in `README.md`. |
| 2 | Untrack `academic_drafts.md` and ignore | PASS | `git rm --cached academic_drafts.md` + added to `.gitignore`. History still contains commit `e447a52` (`NEEDS-DECISION`). |
| 3 | Mark `digital_twin/digital_twin.py` and legacy logs | PASS | Added `LEGACY` docstring header to `digital_twin/digital_twin.py`, updated `controllers/pid_baseline.py` docstring. `digital_twin/digital_twin.py` is retained because `controllers/pid_baseline.py:20` imports `DigitalTwin`. Legacy CSV/JSON logs were later deleted during repo cleanup. |
| 4 | Clean `__pycache__` / check secrets | PASS | Cleared all `__pycache__` dirs. Regex scan of git tree and history found zero tokens/keys/`.env` secrets. |
| 5 | Grep & fix unsupported claims | PASS | Cleaned `digital_twin/cooling_env.py` and `visualization/dashboard.py`. Incidental decimal matches in deleted legacy CSVs were raw telemetry values. |
| 6 | `CoolingEnv.reset()` leakage fix + test | PASS | Saved `_default_heat_gen_watts`, `_default_workload_active_w`, `_default_workload_duty` in `_load_config()` and restored them in `reset()` when omitted. Added regression test in `tests/test_cooling_env.py`. |
| 7 | Evaluator energy sanity & `final_model` reproduction | PASS | Exact match across 5 seeds × 1000 steps: India PPO E=`0.1348`, PF=`0.0098`, band=`96.80%`, OH=`32.0`; Coal PF=`0.0090`; Solar PF=`0.0115`. |
| 8 | `evaluate.py` non-overwriting model-tagged JSON | PASS | Writes `eval_{grid}_{workload}_{model_name}.json` and stores `model_name`/`model_path` in metadata. |
| 9 | `train_ppo.py` explicit `.zip`, config `gamma`, metadata JSON | PASS | Uses binary file handle + explicit `.zip` even when `run_name` contains dots; reads `learning_rate`/`clip_range`/`gamma_discount` from config; writes `<stem>_metadata.json`. Created `rl/models/final_model_metadata.json`. |
| 10 | Dashboard formula panel reads model metadata weights | PASS | Reads `reward_weights` from `rl/models/final_model_metadata.json` (`alpha=0.1, beta=2.0, gamma=0.1`), falls back to `"unknown"`. |
| 11 | Cross-version `PPO.load` compatibility (Python 3.12) | PASS | `PPO.load('rl/models/final_model.zip', device='cpu')` succeeded cleanly on Python 3.12.10 with zero warnings/errors (`501760`, `clip_range=0.1`, `lr=0.0005`). Added `custom_objects` fallback in `evaluate.py` and `dashboard.py`. |
| 12 | Dashboard sidebar toggle & responsive iframe | PASS | Preserves `stHeader` and sidebar toggle controls; hides `#MainMenu`, `footer`, toolbar actions/deploy button/status widget. iframe uses `height=640, scrolling=True` plus same-origin auto-resize JS (min `620 px`). |
| 13 | Missing model/config handling & cold-start caching | PASS | Shows clear `st.error(...)` + `st.stop()` on missing/unreadable config or missing model; wraps simulation with error guard. Uses `@st.cache_resource` and `@st.cache_data`. Laptop-only, measured once: bare cold-start load+sim was `13.96s` on CPU (loading model twice in bare mode); cached server startup was `6.13s`. |
| 14 | Idle state, single Start/Reset, comparison visible | PASS | Verified `applyIdleState()`, single `#btn-start` / `#btn-reset` pair, and always-visible charts/table in `visualization/dashboard.py`. |
| 15 | Persistent disclaimer caption | PASS | Rendered via `st.caption(...)` using exact required wording. |
| 16 | `streamlit.testing.v1.AppTest` smoke test | PASS | Added `tests/test_dashboard.py`; tests initial load, caption, Coal/Solar grid switches, and load levels 1 & 5. |
| 17 | Minimal pinned `requirements.txt` (CPU PyTorch) | PASS | Pinned to verified working versions with `--extra-index-url https://download.pytorch.org/whl/cpu`; no `paho-mqtt` or unused deps. All install cleanly on Python 3.12. |
| 18 | `README.md` with HF Spaces YAML header | PASS | `sdk: streamlit`, `sdk_version: "1.56.0"`, `python_version: "3.12"`, `app_file: visualization/dashboard.py`; results table strictly copied from `data/logs/eval_*_cyclic.json`. |
| 19 | `.gitignore` & artifact sizes | PASS | Verified via `git check-ignore -v`: `final_model.zip` (146 KB), `final_model_metadata.json` (1.3 KB), and `eval_*.json` (~176 KB total) are unignored; other models/logs and `academic_drafts.md` are ignored. Total tracked model+eval payload < 0.4 MB. |
| 20 | `tests/` suite + CI workflow | PASS | `tests/test_cooling_env.py`, `tests/test_evaluation.py`, `tests/test_dashboard.py`; `.github/workflows/ci.yml` runs `python -m pytest -q` on Python 3.12. |
| 21 | `Makefile` | PASS | Targets: `setup`, `test`, `evaluate`, `dashboard`. |
| 22 | `DEPLOY.md` | PASS | Includes Space creation, Write token, remote add & push commands, public-by-default notice, and guide-permission reminder. |
| 23 | Fresh Python 3.12 venv verification | PASS | `.venv312` (Python 3.12.10): `pip install -r requirements.txt` succeeded; current `pytest -q` -> `14 passed in 87.37s`; headless `streamlit run` returned `/_stcore/health -> ok` and `/` HTTP `200`. |
| 24 | `AUDIT.md` produced | PASS | This file. |
| 25 | Final reply summary | PASS | <= 15 lines + commands to run. |

## Detailed Findings

| ID | File / Line | Finding | Status | Action / Notes |
|---|---|---|---|---|
| F-01 | `carbon/carbon_engine.py`, `evaluation/compare_results.py`, `main.py`, `mqtt/mqtt_bridge.py`, `backend/`, `frontend/`, `mqtt/`, `carbon/` | Empty placeholder files/folders implying unimplemented features (`evaluation/plots/` did not exist). | FIXED | Removed empty files (`git rm`) and empty directories; documented as future work in `README.md`. |
| F-02 | `academic_drafts.md` | Draft notes tracked in git (also contains `"validated"` at L107). | FIXED (index) / NEEDS-DECISION (history) | Untracked via `git rm --cached academic_drafts.md` and added to `.gitignore`. Commit `e447a52` still contains it in git history. |
| F-03 | `digital_twin/digital_twin.py` L1-6 | Legacy duplicate simulator uses older emission factors (`india=0.71`, `coal=0.95`, `solar=0.05`). | FIXED | Marked `LEGACY` in docstring. Confirmed unused by `evaluate.py` and `dashboard.py`. |
| F-04 | `controllers/pid_baseline.py` L8-12 | Legacy PID script writes outputs using `digital_twin.py` emission factors. | FIXED | Updated `pid_baseline.py` docstring to mark legacy outputs clearly; removed stale legacy CSV/JSON files during cleanup. |
| F-05 | Legacy CSV logs (deleted) | Previous grep hits were incidental decimal numbers in simulated PID/temp columns, not prose claims. | FIXED | Deleted legacy CSV files during cleanup. |
| F-06 | `digital_twin/cooling_env.py` L21, L26, L328 | Overstated production and standards-compliance wording in docstrings. | FIXED | Replaced with neutral wording (`"Simulated digital-twin model"`, `"simulated Scope 2-style"`). |
| F-07 | `visualization/dashboard.py` L2, L1443 | Overstated wording (`"Real physics simulation"` and similar). | FIXED | Replaced with `"Simulation-based"` and `"Simulated digital-twin model with assumed physical parameters"`. |
| F-08 | `digital_twin/cooling_env.py` L251-265 | `reset()` did not restore `heat_gen_watts`, `workload_active_w`, or `workload_duty` to config defaults when omitted from `options`. | FIXED | Stored immutable `_default_*` fields in `_load_config()` and restored them in `reset()`; added regression test. |
| F-09 | `evaluation/evaluate.py` L521 | Overwrote `eval_{grid}_{workload}.json` across different models and omitted `model_name`/`model_path` in metadata. | FIXED | Now writes `eval_{grid}_{workload}_{model_name}.json` and records `model_name` and `model_path` in metadata. |
| F-10 | `evaluation/evaluate.py` L293 | `resolve_model_path()` did not list `final_model.zip` first. | FIXED | Added `rl/models/final_model.zip` as first candidate. |
| F-11 | `rl/train_ppo.py` L221, L297 | Model names with dots (e.g. `a0.1_b2.0`) previously saved without `.zip`; metadata JSON not emitted; PPO `learning_rate`/`clip_range`/`gamma_discount` were hardcoded instead of read from config. | FIXED | Saves via binary handle with explicit `.zip`; reads PPO params from config (keeping `batch_size=64` to match `final_model`); writes `<stem>_metadata.json`. |
| F-12 | `rl/models/final_model_metadata.json` | Missing metadata sidecar for `final_model.zip`. | FIXED | Created from verified facts, `final_model.zip` zip metadata, `PPO.load`, and `data/logs/train_final_model.csv`; unknown fields (`training_wall_clock_seconds`, `device`) marked `"unknown"`. |
| F-13 | `visualization/dashboard.py` L55-63, L1473 | Formula panel read `alpha`/`beta`/`gamma` from `system_config.yaml` (`0.5/0.4/0.1`) instead of the deployed model's overrides (`0.1/2.0/0.1`). | FIXED | Reads `reward_weights` from `rl/models/final_model_metadata.json` with `"unknown"` fallback. |
| F-14 | `visualization/dashboard.py` L119-121, L1458 | Hid `[data-testid="stSidebarCollapseButton"]`; fixed `height=620, scrolling=False` could clip on smaller viewports/phones. | FIXED | Preserves header & sidebar toggle controls, hides menu/footer/toolbar actions, sets `height=640, scrolling=True` plus same-origin auto-resize JS (min `620 px`). |
| F-15 | `visualization/dashboard.py` L282, L1429 | Missing model/config would raise an uncaught exception stack trace. | FIXED | Added upfront config/model existence checks and simulation `try/except` rendering `st.error(...)` + `st.stop()`. |
| F-16 | `visualization/dashboard.py` L212; `evaluation/evaluate.py` L125 | No cross-version `PPO.load` fallback for Python 3.12 deployment. | FIXED | Added `custom_objects={"lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.1}` fallback. Standard load verified clean on Python 3.12.10. |
| F-17 | `visualization/dashboard.py` L1447 | Persistent disclaimer caption required with exact wording. | FIXED | Added `st.caption(...)` below title. |
| F-18 | `requirements.txt` | Unpinned dependencies and GPU torch risk on HF Spaces. | FIXED | Pinned exact versions with `--extra-index-url https://download.pytorch.org/whl/cpu` and `torch==2.11.0+cpu`. |
| F-19 | `data/logs/ppo_training_india.csv`, `configs/system_config.yaml` | Pre-existing uncommitted working-tree changes present before audit. | NEEDS-DECISION | Left intact; review before committing. |

## Environment Versions Recorded

| Package | Python 3.14 (original) | Python 3.12 (`.venv312` verified) |
|---|---|---|
| `streamlit` | `1.56.0` | `1.56.0` |
| `plotly` | `7.1.0` | `7.1.0` |
| `numpy` | `2.5.0` | `2.5.0` |
| `PyYAML` | `6.0.3` | `6.0.3` |
| `gymnasium` | `1.3.0` | `1.3.0` |
| `stable-baselines3` | `2.9.0` | `2.9.0` |
| `torch` | `2.11.0+cu128` | `2.11.0+cpu` |
| `pytest` | installed (14 passed) | `9.2.0` (14 passed) |

Note: No pinned package failed to install on Python 3.12.10.

## Open Decisions for You (`NEEDS-DECISION`)

1. **Git history rewrite:** `academic_drafts.md` is untracked now, but commit `e447a52` still holds it. Decide whether to rewrite history (`git filter-repo`) or push a clean squash/orphan commit to Hugging Face.
2. **License:** No `LICENSE` file exists yet. Choose one (e.g., MIT, Apache-2.0, or All Rights Reserved) before public release.
3. **Legacy simulator:** `digital_twin/digital_twin.py` is kept only because `controllers/pid_baseline.py` imports `DigitalTwin`; decide whether to refactor `pid_baseline.py` and retire it later.
4. **Repository & Space visibility:** Confirm with your guide before making GitHub or the Hugging Face Space **Public**; keep the Space **Private** until approved.
5. **Pre-existing dirty files:** Review pre-existing edits in `configs/system_config.yaml` before committing.
