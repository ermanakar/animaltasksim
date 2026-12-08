# State-level fingerprints in existing agents — result, December 8, 2026

Milestone 6 of the [research plan](RESEARCH_PLAN.md), run under the
[protocol](AGENT_STATE_FINGERPRINTS_PROTOCOL.md) frozen on December 4. The
protocol file is unchanged since the freeze (its hash is in
[`results/agent_fingerprints_freeze_2026-12-04.json`](results/agent_fingerprints_freeze_2026-12-04.json)),
so the result is reported here.

**Status: exploratory, internally frozen.** Three existing agents, as saved,
played the task schedules of the 43 confirmation mice and were analysed with
the confirmation analysis, unchanged. No agent was retrained or tuned. The
mouse numbers are the confirmed ones from [milestone 5](CONFIRMATION.md).

## Short version

**No agent reproduces the mice's slow state.** The five seeds of each agent
agree on every reading.

| | F1 state beyond history | F2 history beyond state | F3 choices with the lean are faster | F4 stronger lean, slower response |
|---|---|---|---|---|
| Mice (confirmed) | present | present | present | present |
| Flagship (hybrid DDM + LSTM) | present, too weak | present, too strong | present, too strong — **not interpretable** | present, too strong — **not interpretable** |
| Sticky GLM | present, too weak | present, mouse-sized | not applicable | not applicable |
| Bayesian observer | absent | absent | not applicable | not applicable |

- **The drifting state is missing everywhere.** The gain from a drifting side
  bias beyond trial history is zero in all 15 agent seeds. In mice it is
  0.0179 nats per trial and positive in 43 of 43 animals.
- **F1 reads "present" only through the switching form,** at about a quarter
  (flagship) to 60% (sticky GLM) of the mouse value. Its cause is not
  established.
- **The flagship relies on trial history about six times more than mice do**
  once a state is allowed for.
- **The flagship's F3 and F4 labels follow the frozen rule but the numbers
  behind them are arbitrary.** This is a gap in the protocol, described
  below. They are not evidence about the agent's response times.

"Reproduces" was defined as present and mouse-sized. By that definition one
cell reproduces: trial history in the sticky GLM.

## What was run

| Step | Date | Outcome |
|---|---|---|
| Freeze (`plan`) | December 4 | protocol, code (commit 4dbf490), agent files and 43 schedules hashed |
| `check` | December 7 | replay exact; both synthetic players passed the gate |
| `rollout` | December 7 | 645 of 645 agent-animals played (3 agents × 5 seeds × 43 schedules) |
| `run` | December 7 | 15 cohorts fitted; no score printed |
| `summarize` | December 8 | written once |

Each agent seed played 833 sessions and 580,948 trials: the same contrasts,
block probabilities and rewarded sides the mice saw. Nothing was replaced or
rerun.

## Method check

Run before any agent, on the same 43 schedules, 99% intervals.

- **Replay.** A scripted player went through all 833 sessions. Logged
  contrasts, block probabilities, outcomes and actions matched the schedule
  exactly.
- **Synthetic player with history only.** F1 absent (drift −0.0000
  [−0.0001, 0.0000]; switching −0.0010 [−0.0014, −0.0007]); F2 present
  (0.0139 [0.0093, 0.0193]; 0.0133 [0.0088, 0.0188]); F3 and F4 not
  applicable.
- **Synthetic player with slow drift and history.** F1 present (drift 0.0118
  [0.0092, 0.0145]; switching 0.0045 [0.0022, 0.0068]); F2 present (0.0114;
  0.0090); F3 −0.086 [−0.093, −0.078] against −0.10 planted; F4 0.108
  [0.091, 0.123] against 0.20 planted.

The gate passed. As in the earlier method check, the second response-time
effect is recovered at about half its planted size.

## Conditions on the run

All 15 agent seeds met all three conditions.

| Condition | Limit | Flagship | Sticky GLM | Bayesian observer |
|---|---|---|---|---|
| Selected fits not converged | at most 2% | 0% | 0% | 0% |
| Change in held-out score with 81 states | at most 2 × 10⁻⁴ | at most 6.8 × 10⁻⁶ | at most 3.4 × 10⁻⁶ | at most 1.3 × 10⁻⁵ |
| Accuracy at full contrast | at least 0.80 | 0.969 to 0.971 | 0.987 | 0.990 to 0.991 |

## Results

Gains are held-out nats per trial; means over the 43 agent-animals of a seed.
The range shown is across the five seeds. Mouse values are the confirmation
mean and the 10th–90th percentile of animals.

| Quantity | Mice | Flagship | Sticky GLM | Bayesian observer |
|---|---|---|---|---|
| State beyond history, drift | 0.0179 (0.006 to 0.035) | −0.0000 to 0.0000 | −0.0000 to 0.0000 | −0.0000 |
| State beyond history, switching | 0.0123 (0.001 to 0.026) | 0.0021 to 0.0047 | 0.0070 to 0.0081 | −0.0011 to −0.0007 |
| History beyond state, drift | 0.0096 (0.003 to 0.019) | 0.048 to 0.066 | 0.0039 to 0.0044 | −0.0016 to −0.0012 |
| History beyond state, switching | 0.0112 (0.002 to 0.020) | 0.047 to 0.065 | 0.0040 to 0.0049 | −0.0024 to −0.0016 |

Per-seed values with their 99% intervals are in the result file and the
per-seed table listed under Files.

### F1: state beyond history

- **Drift.** No seed of any agent has a 99% interval that leaves the band
  ±0.0002 around zero.
- **Switching.** Present in every seed of the flagship (lowest lower bound
  0.0015) and of the sticky GLM (lowest 0.0052); negative in every seed of
  the Bayesian observer.
- **Size label.** The protocol takes it from the drift contrast, which is
  zero, hence "too weak". The sticky GLM's switching gain on its own lies
  inside the mouse range; the mouse result is carried by both forms.

Why the switching form finds something in two agents that have no designed
slow state is **not established** by this study. The history-only synthetic
player read absent on the same schedules (switching −0.0010), so ordinary
trial history of the kind the analysis models does not produce it. Two
candidates, neither tested here: the sticky GLM updates its weights after
every trial, so its side bias does move during a session; the flagship's
history acts through the decision process and may not have the form the
history terms assume. Separating a latent bias from choice patterns is the
first lead of plan item 7.

### F2: history beyond state

- **Flagship: 0.055 on average, against 0.0096 in mice.** Every seed is above
  the mouse 90th percentile.
- **Sticky GLM: 0.0041,** inside the mouse range, towards its lower end.
- **Bayesian observer: slightly negative.** History terms make its
  prediction worse; it has none.

A description, not a reading: over the `fixed` model, history alone gains
0.058 to 0.082 in the flagship and 0.062 in mice — similar. The difference is
in what a state can absorb. In mice only about 15% of the history gain
remains once a drifting state is included. In the flagship all of it remains.
The flagship's choice dependence looks like trial-by-trial history and
nothing else; much of the mice's looks like a slow state.

### F3 and F4: response time and the state

- **Sticky GLM and Bayesian observer:** not applicable; they answer at a
  fixed moment.
- **Flagship:** the rule gives "present, too strong" in all five seeds. The
  values are −6,200 to −9,700 for F3 and 5,200 to 28,500 for F4, against
  −0.074 and 0.179 in mice. **These are not interpretable.**

The reason is the case the protocol tried to exclude. F3 and F4 regress
response time on the state estimated by the `drift_history` model. In the
flagship that model finds no drift: the median fitted drift size across
agent-animals is at the lowest value the fit allows (0.001) in all five
seeds, against 0.85 in mice, so the estimate is flat and a slope against it
is arbitrary. The protocol skips F3 and F4
when F1 is not present, but F1 counts as present if *either* form passes, and
here only the switching form did. The rule should have required the drift
form. It is recorded as a protocol gap; the frozen labels are kept in the
result file and are not used for any conclusion.

Whether the flagship's response times relate to its choice history at all is
therefore untested here.

## Against the expectations written before the run

| Agent | Expected | Observed |
|---|---|---|
| Flagship | F2 present, F1 absent | F2 present (and too strong). F1 absent in the drift form, as expected; present and weak in the switching form, **not expected** |
| Sticky GLM | F2 weak, F1 maybe | F2 present, at the low end of the mouse range; F1 present and weak (switching only) |
| Bayesian observer | all absent | F1 and F2 absent; F3 and F4 not applicable |

## What this does and does not show

- None of the three agents has the property the confirmation established in
  mice: a slowly drifting side bias that predicts choices beyond trial
  history. Agents that match the mice's summary fingerprints (psychometric,
  chronometric, win-stay, lose-shift) do so without it.
- The flagship's injected win-stay and lose-shift tendencies produce history
  dependence of roughly the mouse size in total, but of the wrong kind: none
  of it behaves like a slow state.
- The Bayesian observer knows nothing of past trials in a form this analysis
  detects, although the task has blocks.
- The agents' response times were not usefully tested.

Limits:

- Exploratory. One analyst, internal freeze, no external registration.
- Three agents, as saved. This says nothing about what a retrained or
  redesigned agent could do.
- The flagship used the fixed history injection of its validated profile; its
  history is set by hand, not learned.
- The same analysis as for the mice, including its known weakness: it cannot
  tell a hidden variable from a pattern in recent choices.
- The F3/F4 rule gap above was found after the run. No rule was changed and
  no stage was repeated.
- No architecture has been changed to target these fingerprints, and this
  result alone does not justify doing so. What follows is plan item 7.

## Files

- Result: [`results/agent_fingerprints_v1.json`](results/agent_fingerprints_v1.json)
- Method check: [`results/agent_fingerprints_v1_check.json`](results/agent_fingerprints_v1_check.json)
- Per-seed values: [`results/agent_fingerprints_v1_unit_values.csv`](results/agent_fingerprints_v1_unit_values.csv)
- Freeze record: [`results/agent_fingerprints_freeze_2026-12-04.json`](results/agent_fingerprints_freeze_2026-12-04.json)
- Protocol: [AGENT_STATE_FINGERPRINTS_PROTOCOL.md](AGENT_STATE_FINGERPRINTS_PROTOCOL.md)
