# State-level fingerprints in agents — protocol, December 1, 2026

Milestone 6 of the [research plan](RESEARCH_PLAN.md). Milestones 3 to 5 found,
and then [confirmed on untouched animals](CONFIRMATION.md), that a slowly
changing side bias predicts mouse choices beyond trial history, that trial
history predicts beyond that bias, and that the bias relates to response
speed. This protocol defines those results as fingerprints and asks whether
any existing agent shows them.

**Status: exploratory, internally frozen.** Agents are software and can be
re-run at will, so nothing here is a confirmation. This document is a draft
until the `plan` stage records its hash; after that it is not edited, and
results go in a separate report.

No agent is retrained, tuned or changed for this study. No animal data is
downloaded.

## Question

When an existing agent plays the task schedules the confirmation mice played,
and its choices are analysed exactly as the mice's were, does it show:

1. a slow latent state beyond trial history,
2. trial history beyond that state,
3. the two response-time relations of the state?

## What was already seen

- Every mouse result of milestones 1 to 5, including per-animal values.
- The six classic fingerprints of the flagship agent (psychometric,
  chronometric, win-stay, lose-shift, lapse, bias) from earlier validation.
- The source code of the agents, read to build the runner.
- While the runner was built: each agent was run once on a made-up schedule
  of 560 trials to check that it runs and is reproducible (no behaviour was
  examined), and the method check below was dry-run on the development
  animals' schedules with synthetic players.
- **No agent has been analysed with the within-animal models.** No held-out
  state or history gain of any agent is known to the project.

### Expectations, written before any agent is analysed

Recorded so they can be wrong in public. They do not enter any decision rule.

- **Flagship:** F2 present (win and lose tendencies are injected), F1 absent
  (nothing in it changes over tens of trials). F3 and F4 are then not read.
- **Sticky GLM:** F2 present but weak. F1 may be present, because it keeps
  learning and its weights move slowly; if so, that is a finding about online
  learning, not a failure of the analysis.
- **Bayesian observer:** all absent. It has no memory of any kind and serves
  as the negative reference.

## Agents

Existing agents only, at the code and saved files whose hashes the plan
records. Mouse task (`ibl_2afc`) only.

| Agent | Source | Units |
|---|---|---|
| Flagship hybrid DDM-LSTM with history injection | `runs/contrast_fix_5seed`, final `model.pt` and `config.json` of each seed | 5 trained seeds |
| Sticky GLM, sampled choices | hyper-parameters saved in `runs/20260215_ibl_stickyq_v2/config.json`, with `sample_actions` on | 5 seeds |
| Bayesian observer | default parameters in `agents/bayes_observer.py` | 5 seeds |

Seeds are 42, 123, 456, 789 and 1337, as in earlier validation.

Left out, with reasons:

- **Plain DDM baseline:** it exists only for the macaque task.
- **Flagship without history injection:** the code of its learned history
  path was changed after these weights were saved, so it cannot be run as the
  agent that was trained.
- **Adaptive control agent and PPO:** the first was built for other tasks and
  the second has never matched the classic fingerprints.

Note on the sticky GLM: as saved, it always takes the likelier side. The
analysis models a chooser with some randomness, as a mouse is, and cannot
score a deterministic one. The agent's own existing switch `sample_actions` is
therefore turned on, so that it chooses with the probabilities it computes.
This is the one departure from a saved setting, decided December 1 before any
agent was analysed. Nothing else about the agent is changed.

Notes on running the flagship:

- It is played by the current code. The saved weights lack eight parameters
  added to the model later. Those feed only the learned stay tendency, which
  history injection replaces, so they cannot affect this agent's behaviour.
  The runner stops if any other parameter is missing or unexpected.
- Its input "position in the session" is the fraction of the session elapsed,
  as in training, computed from each session's real length.

If an agent cannot be run without changing its behaviour, it is dropped and
the reason recorded. It is not repaired.

## Design: agents play the mice's schedules

- **Schedules.** The 43 confirmation animals and their 833 eligible sessions.
  For each session the agent sees the same sequence of signed contrasts and
  block probabilities, trial for trial. Trials the mouse omitted are ordinary
  trials for the agent.
- **Reward on zero-contrast trials.** The rewarded side is the one the
  mouse's own outcome implies. Where the mouse omitted, it is drawn once from
  the block probability with a fixed seed. Nothing else about the mouse's
  behaviour reaches the agent.
- **One agent-animal per mouse schedule.** Each seed of each agent plays all
  43 schedules, giving a cohort of 43 agent-animals with the session counts
  the mice had (median 16). The statistical resolution is therefore the one
  the mouse analysis had.
- **Memory.** Each agent-animal is one agent object playing its sessions in
  order, one episode per session, through the agent's own unchanged loop.
  Whatever that loop resets at the start of an episode is reset; whatever it
  keeps is kept. In practice the flagship and the observer carry nothing
  across sessions, and the sticky GLM starts untrained and keeps what it
  learns.
- **Replay.** The environment has a schedule-replay option, off by default,
  that takes stimuli, blocks and rewarded sides from a list instead of
  sampling them. It changes no agent and no default behaviour.
- **Logs.** Every session is written as standard schema-valid trial records
  and compared with the schedule trial for trial before use. The records are
  kept compressed; choices, outcomes and response times are read from them.

Why the confirmation schedules: the mouse values used for comparison were
measured on them, so agent and mouse numbers come from identical task input
and identical analysis.

## Analysis

Unchanged from the confirmation: the six models, cross-fitting on alternating
sessions, the state estimate b̂ and the response-time regressions, at the code
versions whose hashes the plan records. No setting is tuned on agent data.

## Fingerprints

| | Fingerprint | Quantity | Mouse value (confirmation, mean and 10th–90th percentile of animals) |
|---|---|---|---|
| **F1** | State beyond history | `history` − `drift_history`; `history` − `switching_history` | 0.0179 (0.006 to 0.035); 0.0123 (0.001 to 0.026) |
| **F2** | History beyond state | `drift` − `drift_history`; `switching` − `switching_history` | 0.0096 (0.003 to 0.019); 0.0112 (0.002 to 0.020) |
| **F3** | Choices with the lean are faster | choice × b̂ on log response time | −0.074 (−0.170 to 0.014) |
| **F4** | Stronger lean, slower response | \|b̂\| on log response time | 0.179 (−0.006 to 0.398) |

The numbers above are rounded. The exact values are computed from the
confirmation snapshots in `docs/results/` and recorded in the plan.

F3 and F4 relate response time to the estimated state, so they are read only
where that makes sense. They are recorded as "not applicable", not as absent,

- for an agent that always answers at the same moment, and
- for any agent seed where F1 is not present. With no state detected the
  estimate b̂ is flat, and a regression on a flat quantity gives arbitrary
  numbers. The dry run of the method check on development schedules showed
  exactly this for the history-only player.

Left out on purpose: the omission relation (confirmed but not robust, and
these agents never omit), the form of the state and the block-change lag (no
confirmed mouse claim).

## Decision rules

Per agent seed, over its 43 agent-animals, with 99% bootstrap intervals over
agent-animals (10,000 resamples), as in the confirmation.

Each fingerprint gets one reading:

- **present:** the confirmation rule is met. F1: the lower bound exceeds
  δ = 0.001 for at least one contrast. F2: for both. F3: the upper bound is
  below −0.02. F4: the lower bound exceeds 0.02.
- **opposite:** every contrast's interval lies wholly beyond the same
  threshold on the other side of zero.
- **absent:** the interval excludes an effect of that size. F1 and F2: the
  upper bound is below δ for every contrast. F3 and F4: the whole interval
  lies within ±0.02.
- **unresolved:** anything else.

A present fingerprint also gets a size label, from the drift contrast for F1
and F2:

- **mouse-sized:** the agent cohort mean lies within the 10th–90th percentile
  range of the confirmation animals;
- **too weak** or **too strong** otherwise.

**Reproduces** means present and mouse-sized.

Per agent, the reading is the one shared by at least four of its five seeds;
otherwise "mixed", with all five shown.

The headline is a table of three agents by four fingerprints. There is no
overall score and no ranking.

## Method check before any agent is run

No agent is run or read until all three parts pass.

1. **Replay is exact.** A scripted player with random actions and latencies,
   including omissions, plays every session of every schedule. Its logged
   contrasts and block probabilities must equal the schedule, its logged
   outcomes must follow the scheduled rewarded side, and its logged actions
   must equal the actions sent.
2. **A synthetic player with history only** (trial-history weights of the
   size used in the recovery study, no state, response time unrelated to any
   state) goes through the frozen analysis on the 43 schedules. F1 must not
   read present; F2 must read present; F3 and F4 must not read present
   (with no state detected they are "not applicable").
3. **A synthetic player with slow drift and history** (the drift of the
   recovery study, log response time changed by −0.10 × choice × drift and
   +0.20 × |drift|): F1 to F4 must all read present.

Both synthetic cohorts must also meet the fit conditions below. The planted
response-time effects are larger than in the earlier method check because the
earlier check recovered the second one at half size, and the rule here uses a
99% interval. Sizes of the recovered effects are reported; the gate does not
require them to be mouse-sized.

If any part fails, the study stops and the failure is the result. The check
may be repaired only under a new dated protocol.

## Conditions on the run

Checked at the summary, per agent seed. If one fails, that seed's numbers are
reported and no reading is drawn from them.

- At most 2% of selected fits report non-convergence.
- Refitting both drift models with 81 states changes held-out scores by at
  most 2 × 10⁻⁴ nats per trial on average.
- The agent's accuracy at full contrast is at least 0.8. An agent that cannot
  do the task is not interpreted.

## Reported without a reading

- Mean held-out loss of each model, gains over `fixed`, and fitted drift
  parameters, per agent seed, beside the mouse values.
- The cohort mean of every fingerprint quantity per seed.

## What each outcome will be taken to mean

- **No agent shows F1:** the agents lack a slowly changing bias. This is the
  expected result. It permits a next protocol that adds one to an agent and
  tests it against these same fingerprints.
- **An agent shows F1:** the property that produces it is identified by
  switching existing parts off, under a new protocol, before anything is
  added.
- **An agent reproduces all applicable fingerprints:** it matches these
  measures at this resolution. It is not shown to work the way a mouse does.
- **F2 absent in the flagship:** the injected history does not survive the
  analysis the mice were given, which would call the earlier win-stay and
  lose-shift match into question.
- **Bayesian observer shows anything:** the analysis reads structure into a
  memoryless player on these schedules, and no agent reading is trusted.

In every case, a match is agreement on four measures under one task. It says
nothing about mechanism in animals.

## Limits

- Exploratory; one analyst; internal freeze only.
- The mouse reference is the confirmation cohort of 43 animals from one public
  dataset. The percentile ranges are wide because animals differ.
- Mice carry everything across sessions; the flagship carries nothing.
- Mouse sessions are longer than the 400-trial episodes the agents were built
  around.
- Agents were trained or tuned against summary statistics of the same public
  dataset. Reproducing a fingerprint is not an independent prediction unless
  that fingerprint was never a training target. None of F1 to F4 was.
- The flagship's response times come from its own decision process, which was
  fitted to mouse chronometric data; F3 and F4 are read with that in mind.
- The flagship is the July five-seed agent. A later recalibration on the
  120-session reference exists for one seed only and is not tested here.
- "Absent" is defined by the size thresholds above, not by proof of zero.
- Five seeds per agent describe seed variation only roughly.

## Stages

One script, written and tested without analysing any agent:

```bash
python -m scripts.agent_state_fingerprints --stage plan       # hashes this file, the code, the agents and the schedules
python -m scripts.agent_state_fingerprints --stage check      # replay and synthetic players; no agent
python -m scripts.agent_state_fingerprints --stage rollout    # agents play the schedules; prints no behaviour
python -m scripts.agent_state_fingerprints --stage run        # frozen analysis; prints no score
python -m scripts.agent_state_fingerprints --stage summarize  # written once
```

Outputs go to a new local directory, `runs/agent_state_fingerprints_v1`.
Portable copies of the result go under `docs/results/`.
