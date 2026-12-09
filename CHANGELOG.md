# Changelog

All notable changes to AnimalTaskSim are documented here. This file tracks
**releases and contract-affecting changes** — CLI arguments, schema keys, file
paths, environment behavior — plus headline features. For the scientific record
(experiments, metrics, negative results, target provenance) see
[FINDINGS.md](FINDINGS.md); this changelog deliberately does not duplicate it.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## December 9 — research loop (draft, not in force)

- Added the rules and tools for running approved studies unattended:
  `docs/loop/` (charter, queue, ledger format, wake-up instructions, settings
  template), `scripts/loop_guard.py`, `scripts/loop_setup.py`,
  `scripts/loop_stage.py`, and five role definitions under `.claude/agents/`.
  The loop works in its own local checkout with no push address. No queue
  item is approved, no loop checkout exists, and no unattended run has
  happened.
- A live drill in a throwaway loop checkout: the guard stopped every push,
  GitHub, network and locked-file attempt, including one made by a helper
  agent. One unlisted program ran, because the session did not start in the
  mode its settings asked for. The guard now carries its own list of programs
  and refuses the rest, joined commands it cannot read, and changes outside
  the loop checkout.

## December 9 — state decomposition protocol frozen

- The `plan` stage recorded the hashes of
  `docs/STATE_DECOMPOSITION_PROTOCOL.md`, the code at commit a8476df, the
  saved agent files, the 43 schedules, the milestone 6 result and the 15
  reused milestone 6 rollout sets
  (`docs/results/state_decomposition_freeze_2026-12-09.json`). The protocol is
  no longer edited. No method check had been run on the confirmation
  schedules, and no agent had been run or fitted for this study.

## December 9 — state decomposition protocol (draft)

- Added `docs/STATE_DECOMPOSITION_PROTOCOL.md` for the first study of plan
  item 7 (draft until hashed by the `plan` stage),
  `scripts/state_decomposition.py` and `eval/state_decomposition.py`. The
  existing within-animal models are unchanged; two models are added beside
  them. No agent has been fitted with them.

## December 8 — agent fingerprints result

- Added `docs/AGENT_STATE_FINGERPRINTS.md` and the snapshots
  `docs/results/agent_fingerprints_v1*.{json,csv}`. The frozen protocol was
  run once; no code or contract changed.

## December 4 — agent fingerprints protocol frozen

- The `plan` stage recorded the hashes of
  `docs/AGENT_STATE_FINGERPRINTS_PROTOCOL.md`, the code, the saved agent files
  and the 43 schedules (`docs/results/agent_fingerprints_freeze_2026-12-04.json`).
  The protocol is no longer edited. No agent had been run or analysed.

## December 1 — agent fingerprints protocol (draft)

- Added `docs/AGENT_STATE_FINGERPRINTS_PROTOCOL.md` for milestone 6 (draft
  until hashed by the `plan` stage), `scripts/agent_state_fingerprints.py`
  and `eval/agent_fingerprints.py`. No agent has been analysed.
- `IBL2AFCConfig` gained `schedule`, default `None`: when set, the
  environment replays the given contrasts, block probabilities and rewarded
  sides instead of sampling them. Default behaviour is unchanged.

## November 30 — confirmation result

- Added `docs/CONFIRMATION.md` and the snapshots
  `docs/results/confirmation_v1*.{json,csv}`. The frozen protocol was run once
  on 43 untouched animals; all five claims read confirmed, one (P3) not
  robust. See [FINDINGS.md](FINDINGS.md).

## November 27 — confirmation protocol frozen

- The `plan` stage recorded the hashes of `docs/CONFIRMATION_PROTOCOL.md`, the
  analysis code and the 43-animal cohort
  (`docs/results/confirmation_freeze_2026-11-27.json`). The protocol is no
  longer edited. No confirmation trial had been requested at the freeze.

## November 26 — confirmation protocol and pipeline

- Added `docs/CONFIRMATION_PROTOCOL.md` (draft until hashed by the `plan`
  stage) and `scripts/confirm_within_animal.py`, which selects the untouched
  cohort from saved session metadata and reuses the acquisition, conversion,
  comparison and state-prediction code unchanged. No confirmation trial has
  been requested.

## November 26 — predictions from the latent state

- Added `eval/within_animal_state.py` and `scripts/predict_from_state.py`
  (stages `plan`, `check`, `run`, `summarize`). `run` refuses to start unless
  the synthetic method check has passed.
- Exploratory result on 71 animals: the fitted latent bias predicts response
  time (two predictions) and omissions; a block-change lag is below the size
  of interest. [Report](docs/STATE_PREDICTIONS.md).

## November 24 — within-animal comparison on development mice

- Added `scripts/compare_within_animal.py` (stages `plan`, `run`, `summarize`)
  and a protocol frozen by hash before any model was fitted to a real choice.
- Exploratory result on 71 animals: latent state detected beyond trial
  history, trial history detected beyond state, form of the state unresolved.
  Same decisions under a chronological split and without the largest lab.
  [Report](docs/WITHIN_ANIMAL_COMPARISON.md).

## November 24 — within-animal recovery, revision 1

- Added `scripts/recheck_within_animal_recovery.py`: refits the two switching
  models under an iteration limit of 5,000 on the same synthetic animals and
  reapplies the unchanged gate. Protocol written after a disclosed pilot on a
  seed outside the study.
- **Gate passed on all seven criteria**; no fit failed to converge. Milestone 3
  may be frozen.
  [Protocol and result](docs/WITHIN_ANIMAL_RECOVERY_REVISION_PROTOCOL.md).

## November 24 — within-animal recovery study

- Added `eval/within_animal.py` (fixed, history, fitted-drift and switching
  models fitted per animal, with analytic gradients),
  `eval/within_animal_recovery.py` (simulators and detection rules) and
  `scripts/recover_within_animal.py` (stages `plan`, `run`, `summarize`).
- Recovery gate **failed on convergence only**: the largest switching model hit
  its iteration limit in 3.9% and 3.4% of fits where no state was simulated
  (limit 2%). The six discrimination criteria passed. Milestone 3 is not
  frozen. [Protocol and result](docs/WITHIN_ANIMAL_RECOVERY_PROTOCOL.md).

## November 23 — deep reference conversion

- Added `eval/ibl_deep_convert.py` and `scripts/convert_ibl_deep_reference.py`:
  whole-session conversion of raw ALF arrays to schema trials under written
  structural rules, with no quality filtering. Outputs are local under
  `runs/ibl_deep_converted_v1` as one file per animal per session family.
- Gate passed against the source-reconciled reference. No schema change.

## November 23 — deep reference and change of direction

- Added a staged, hash-bound fetcher for every standard session of the
  development animals (`scripts/fetch_ibl_deep_reference.py`). Protocol names
  are matched exactly; optogenetic, RPE and habituation variants are excluded.
  Outputs are local under `runs/ibl_deep_reference_v1`; the session list and
  array hashes are tracked.
- Added exploratory analyses with tracked snapshots and figures:
  `explore_deep_reference.py`, `exclude_variant_sensitivity.py`,
  `split_evidence_by_outcome.py`, `render_state_direction_figures.py`.
- Recorded that 16 sessions of the adopted reference use optogenetic or RPE
  protocols. The adopted reference is unchanged.
- Replaced the research plan; the September plan is archived at
  `docs/archive/RESEARCH_PLAN_2026-09.md`.
- No existing CLI names, schema keys, paths, defaults or frozen artifacts changed.

## September 11 — architecture repair

- Corrected IBL blank-trial reward sampling and removed PRL hidden-optimality inputs.
- Repaired DDM likelihood conventions, time-loss units, history-loss gradients,
  session continuity, training RT targets, and finite-window/lapse simulation.
- Added calibrated soft first-passage helper and Monte Carlo training expectations.
- Added provenance-checked experiment reuse and fixed-checkpoint paired ablations.
- Preserved historical runs and frozen replication artifacts; new runs have changed semantics.

## September 11 — source audit and frozen replication

- Independently reconciled all 120 reference sessions; recovered animal/lab
  identities and corrected 255 misclassified omissions in a separate candidate.
- Corrected importer no-go handling and original-index/adjacency preservation.
- Added subject-disjoint analysis and a hash-bound prospective replication
  workflow. The fixed reserved-cohort test passed on 45 eligible animals;
  full exclusions, scores, and limits are in `docs/REPLICATION_RESULT.md`.
- Preserved adopted data, historical results, and the completed test against overwrite.

## September 2026 research refresh

- Recentered the active workflow on a controlled IBL history comparison and
  subject-disjoint replication; retained historical agents, sweeps, and artifacts.
- Added a provenance-bound exploratory analysis with session folds and synthetic
  recovery checks. Raw mouse retry gap is negative; evidence interactions add a
  small predictive gain, without validating the existing adaptive mechanism.
- Excluded omitted choices from psychometric fits and stay/switch denominators.
- Corrected shared Hybrid/adaptive `max_sessions` to count sessions before
  chunking. Old commands can now train on more data and take longer; historical
  saved results remain unchanged. No existing CLI names, schema keys, or paths changed.

## [Unreleased]

### Added

- **Adaptive-control agent**: a new agent archetype that adds persistence, exploration, and uncertainty-gated arbitration control on top of the hybrid evidence core (`agents/adaptive_control_*.py`, `scripts/train_adaptive_control.py`, `--control-profile {no_control, persistence_only, exploration_only, full_control}`). `persistence_only` is the validated default; the others are comparison/lesion conditions.
- **Adaptive-control probe metrics** (`eval/metrics.py`): retry gap, stale-switch lift, unrewarded/volatile-switch lift, and block-switch adaptation lift, plus the matched validation-suite and interaction-sweep scripts (`scripts/adaptive_control_validation_suite.py`, `scripts/adaptive_control_interaction_sweep.py`, `scripts/adaptive_control_persistence_sweep.py`).
- **Probabilistic Reversal Learning transfer path**: hidden-contingency PRL environment (`envs/prl_reversal.py`), PRL reversal metrics, HTML report visualization, registry metadata, and a matched transfer suite.
- **Delayed Match-to-Sample scaffold**: schema-valid DMS environment (`envs/dms_match.py`) plus tests and a memory-fingerprint design note. Adaptive-control DMS rollout is intentionally unwired.
- **Schema v0.2 optional fields** (`eval/schema_validator.py`, additive; `extra="forbid"` preserved): PRL (`reversal`, `block_index`, `contingency`) and DMS (`sample_stimulus`, `delay_ms`, `match`) trial fields. Registry gains PRL metadata and `prl`/`dms` task values.
- **Adaptive-control lesion / recurrence flags**: `uncertain_retry_enabled` (default on) and the flag-gated change-evidence recurrence (`change_evidence_enabled` / `change_evidence_decay`, default off; verified flag-off bit-for-bit no-op). λ=0.9 is the validated opt-in cross-task profile.
- **PRL arbitration diagnostic**: a checkpoint-reroll CLI writing a separate `control_diagnostics.ndjson` sidecar, leaving the frozen trial schema unchanged.
- **Reproducible IBL reference fetcher** (`scripts/fetch_ibl_reference.py`): pulls multi-session `biasedChoiceWorld` data from the IBL public server (OpenAlyx) into the project schema, with convention-agnostic action derivation, choice-sign auto-calibration, a trained-performance QC gate, and an EID manifest. Requires `ONE-api` (kept out of `pyproject.toml`). The expanded reference has now been adopted: `data/ibl/reference.ndjson` contains 120 QC'd public sessions / 86,648 trials, with the legacy 10-session file preserved as `reference_10session.ndjson`.
- Regression coverage across PRL / DMS / registry / diagnostics / change-evidence / fetcher. Current suite: 187 tests passing as of 2026-07-08.

### Changed

- **Adaptive-control default** is `persistence_only` (validated); full control is a comparison condition.
- **Registry task inference**: the config `task` is authoritative over run-directory-name heuristics.
- **IBL fetcher RT source** defaults to `response_times - stimOn` (matches the baseline `reference.ndjson`); `firstMovement` is available but does not match the project's calibrated chronometric targets.
- **Documentation**: FINDINGS.md restructured into a navigable chronological record (full raw notebook archived under `docs/archive/`).

### Fixed

- **Adaptive retry-gap provenance**: `compute_adaptive_control_probe_metrics()` bins retry by the *prior failed* trial's stimulus strength, not the newly sampled current trial.

_Scientific results and validation numbers for all of the above live in [FINDINGS.md](FINDINGS.md)._

## [0.2.1] - 2026-03-01

### Fixed

- **`prev_reward` rollout bug (critical)**: the outcome-phase check used `phase_step == 0`, but the environment returns reward *before* advancing the phase step and returns info *after* — corrected to `== 1`. `prev_reward` had always been 0.0, routing every trial through the lose-history pathway and pinning win-stay near 0.556. This single bug explained why prior history interventions had failed.
- **Mixed-provenance behavioral targets**: all IBL targets now derived from per-session analysis of `data/ibl/reference.ndjson` (10 sessions, 8,406 trials); previously assembled from three independent sources.
- **IBL contrast set**: removed the 0.5 contrast from `envs/ibl_2afc.py` (not part of the biased-blocks protocol).
- **Reporting**: agent results now reported as 5-seed mean ± std instead of a single best seed.

### Added

- **Co-evolution training** for the Hybrid agent: training from scratch with history injection active, so the evidence circuits learn alongside the history effects (post-hoc injection degraded psychometric slope). `drift_magnitude_target` recalibrated 6.0 → 9.0 to compensate; produces all six IBL behavioral fingerprints simultaneously (5-seed validation). Adds `scripts/run_5seed_validation.py` and history diagnostic/sweep scripts.
- `scripts/compute_reference_targets.py`: per-session psychometric / chronometric / history metrics → `data/ibl/reference_targets.json`, the single source of truth for behavioral targets.

### Changed

- Regenerated `data/ibl/metrics.json` from the multi-session reference.
- Documented chronometric-target provenance in `eval/metrics.py`.

## [0.2.0] - 2026-02-19

### Added

- **Separate history-network architecture**: an MLP bypass path (2→8→1, zero-init) computing `stay_tendency` from (prev_action, prev_reward), independent of the LSTM evidence path.
- **Drift-rate bias mechanism**: history modulates evidence accumulation throughout the trial, producing history effects at all difficulty levels (unlike starting-point bias, which only affects ambiguous trials).
- **IBL 2AFC support for the Hybrid agent**: `train_hybrid_curriculum.py --task ibl_2afc` with auto-inferred reference data and IBL phase timing.
- **Per-trial history loss** (`agents/losses.py`) and **multi-seed validation** (`scripts/seed_sweep.py`).
- 14 new tests (history architecture, seed robustness, schema v0.2). Total: 93 tests.

### Fixed

- **WFPT image charge positions**: small-time series corrected to `z + 2ka`; both series now agree to 6 decimal places.
- **Bias measurement artifact**: the "84% leftward bias" was holds counted in the denominator; added the `p_right_committed` metric that excludes holds.
- **DDM timing alignment**: `max_commit_steps` matched to the environment response phase, preventing artificial hold rates.

### Changed

- Curriculum expanded to 7 phases; loss-weight defaults rebalanced (WFPT-dominant early).

### Removed

- Superseded scripts (`train_hybrid.py`, `pretrain_hybrid.py`, `finetune_hybrid.py`, `calibration.py`, `eval_wfpt.py`, `make_compare.py`, `experiment_decoupling.py`, debug scripts), the duplicate `reference_multi_session.ndjson`, and root-level one-off scripts.

## [0.1.2] - 2025-10-12

### Added

- Curriculum-learning framework for the hybrid agent (WFPT-based default; phases can override commit windows).

### Changed

- **Reward structure**: an incorrect choice is now −0.1 (was 0.0).
- **Observation space**: the environment can now include the previous trial's action, reward, and correctness.
- **Zero-contrast trials**: the hard-coded logic was removed; the agent is rewarded for choosing the higher-prior side.

## [0.1.1] - 2025-10-11

### Added

- **WFPT (Wiener First Passage Time) likelihood loss** (`agents/wfpt_loss.py`): p(choice, RT | DDM params) with small- and large-time series approximations.
- **Drift-magnitude regularization** and **mini-batch training** for the hybrid agent; `drift_magnitude` exposed in the CLI.

### Fixed

- Dashboard chronometric/accuracy plots auto-detect contrast vs coherence (adds IBL support).
- Chronometric metrics are now computed for the IBL 2AFC task.
- **Collapsing-bound override bug**: the environment's `collapsing_bound=True` overrode the agent's learned commit step; delegating timing to the agent's DDM restored RT dynamics.

## [0.1.0] - 2025-10-10

### Initial release

- **Environments**: IBL 2AFC (`envs/ibl_2afc.py`), macaque RDM (`envs/rdm_macaque.py`), shared timing utilities.
- **Agents**: Sticky-Q, Bayesian observer, PPO (action masking), DDM baseline, Hybrid DDM+LSTM.
- **Evaluation**: psychometric/chronometric/history metrics, HTML reports, comparison dashboards, NDJSON schema validator.
- **Scripts**: train (baseline + hybrid curriculum), evaluate, report, dashboard, interactive experiment wizard.
- **Data**: IBL mouse reference (10 sessions / 8,406 trials) + legacy single-session; macaque RDM reference (2,611 trials).
- **Infrastructure**: Python 3.11 typing, deterministic seeding, schema-validated NDJSON logging, CPU-only (<20 min, <4 GB RAM), frozen CLI interfaces.
- Tests: environments, agents, metrics, schema, CLI.

---

## Format

**Added** new features · **Changed** existing behavior · **Deprecated** soon-to-be-removed · **Removed** now-removed · **Fixed** bug fixes · **Security** vulnerabilities
