# What the switching gain is made of — protocol, December 9, 2026

First study under item 7 ("sharper analysis") of the
[research plan](RESEARCH_PLAN.md). [Milestone 6](AGENT_STATE_FINGERPRINTS.md)
found that a switching state improves held-out prediction beyond trial
history in two agents that were not built with a slow state, by 0.002 to
0.008 nats per trial, while a drifting state adds nothing. The cause was left
open. This protocol asks what that gain is made of, using only agents and
synthetic players whose inner workings are known.

**Status: draft. Exploratory, to be internally frozen.** This document is a
draft until the `plan` stage records its hash; after that it is not edited,
and results go in a separate report. It was written after the milestone 6
result was known, and it exists because of that result.

No mouse data is read. No agent is retrained or tuned.

## Question

When `switching_history` predicts an agent's held-out choices better than
`history`, is that because

1. the agent's choices do not have the form the `history` model assumes, with
   nothing changing slowly (**form only**),
2. something in the agent changes slowly and a side bias alone does not
   account for it (**slow state, more than a side bias**), or
3. the agent has a slowly changing side bias, the thing the mouse result is
   about, and nothing more (**slow side bias**)?

The current analysis cannot tell these apart, and this is why. The drift
model adds one number, a side bias, to a single shared set of weights. The
switching model gives each of its three states a full set of weights of its
own: every contrast weight, the block weight and every history weight. It can
therefore gain from anything those weights can express, including a mix of
response rules with no persistence at all.

## What was already seen

- Every result of milestones 1 to 6, including the per-seed switching gain of
  each agent and the fitted drift sizes.
- The source code of the analysis and of the three agents, read on December 9
  to form the explanations below. The saved weights of the sticky GLM were
  printed.
- Each agent with one part switched off was run once on a made-up schedule of
  60 trials to check that it runs. No behaviour was examined.
- Three dry runs of the synthetic method check, described next.
- **Nothing was computed from any agent rollout after the milestone 6
  summary.** The two new models have not been fitted to any agent.

What the code shows, as fact:

- **Sticky GLM.** It updates its three weights (contrast, previous choice,
  contrast strength) after every trial with step 0.05. In milestone 6 every
  agent-animal started from zero weights and kept what it learned across
  sessions. So its weights are never fixed: they start at zero and move with
  every trial.
- **Flagship.** History enters its decision process as a starting-point shift
  and as a drift term that is switched off in proportion to contrast. 5% of
  trials are random guesses. Its network carries a recurrent state from trial
  to trial within a session and is told how far through the session it is.
- **Bayesian observer.** No memory.

### Dry runs on synthetic players, and what they changed

The synthetic part of the method check was run three times while the code was
built, on the schedules of 43 development animals (first 20 sessions each,
576,969 trials) with synthetic players only. Each run led to a change, made
before any agent was fitted. Intervals are 99%.

1. **First run: one player too weak to test anything.** The sensitivity
   player, with a low state at 0.35 of full sensitivity, gave a total
   switching gain of 0.0000 [−0.0006, 0.0006] and a persistence gain of
   0.0011 [0.0006, 0.0017], unresolved. The form player gave a total of
   0.0003. Both were far below the 0.002 to 0.008 this study has to explain.
   *Change:* the low state now ignores the stimulus, and the form player's
   history is three times the usual strength.
2. **Second run: the side-bias model is not specific.** The stronger
   sensitivity player, which has no side bias, gave a side-bias gain of
   0.0121 [0.0088, 0.0154]. Side-bias states can imitate a stretch of
   inattention by flipping their lean. *Change:* a side bias is now read only
   when the full switching model adds nothing beyond the side-bias model
   (quantity R below), and the gate asks for each player's exact reading.
3. **Third run: all four players read as built.**

| Player | T | P | B | R | Reading |
|---|---|---|---|---|---|
| History only | −0.0008 | −0.0005 | −0.0001 | −0.0007 | no gain |
| Drift and history | 0.0043 | 0.0046 | 0.0088 | −0.0045 | slow side bias |
| Sensitivity states | 0.0201 | 0.0177 | 0.0121 | 0.0080 | slow state, more than a side bias |
| Form only | 0.0085 | −0.0006 | −0.0000 | 0.0085 | form only |

Two things this already shows, on synthetic players:

- **A form mismatch alone, with nothing slow, produces a total switching gain
  of 0.0085** (43 of 43 synthetic animals), the size seen in the agents. The
  total gain is therefore not evidence of a slow state.
- The drift model stayed at zero for every player without a drifting bias,
  including the sensitivity player.

### Expectations, written before any agent is fitted

Recorded so they can be wrong in public. They do not enter any decision rule.
Confidence is moderate for the sticky GLM and low for the flagship.

- **Sticky GLM as run:** slow state, more than a side bias. With learning
  switched off: no gain. With a trained start: still a slow state, smaller.
- **Flagship as run:** form only. Without history: no gain. Without guesses:
  smaller. Without carried state: unchanged.
- **Bayesian observer:** no gain.

## Two new models

Both are fitted and scored exactly like the existing models (same predictors,
same penalties, same alternating-session cross-fit, same held-out scoring).
The existing models are not changed.

- **`mixture_history`.** `switching_history` with the three rows of its
  transition matrix forced equal. Which state applies on a trial is then
  independent of the trial before: the states can express a mix of response
  rules but cannot persist. Fitted from the two standard starts and from the
  fitted `switching_history` solution, keeping the best training objective,
  so that a poor optimum is not mistaken for a need for persistence.
- **`bias_switching_history`.** One shared set of weights, as in `history`,
  plus three states that differ only by a number added to the log-odds, with
  a free transition matrix. This is the on-off counterpart of the drift
  model: a slow side bias and nothing else.

`history` is a special case of both, and both are special cases of
`switching_history`.

## Quantities

Held-out nats per trial, per agent-animal, then the mean over the 43
agent-animals of a unit.

| | Quantity | Definition |
|---|---|---|
| **T** | Total gain (the milestone 6 quantity) | `history` − `switching_history` |
| **M** | Gain of a mix without persistence | `history` − `mixture_history` |
| **P** | Gain that needs persistence | `mixture_history` − `switching_history` |
| **B** | Gain of side-bias states alone | `history` − `bias_switching_history` |
| **R** | Gain beyond side-bias states | `bias_switching_history` − `switching_history` |

T = M + P = B + R exactly. M carries the cost of three sets of weights and may
be negative; P compares two models with the same weights and isolates
persistence. M is reported without a reading.

## Units

All play the 43 confirmation schedules (833 sessions, 580,948 trials), seeds
42, 123, 456, 789 and 1337, as in milestone 6. Each lesion changes one thing.

| Unit | What is changed | Rollouts |
|---|---|---|
| Sticky GLM, as run | nothing | reused from milestone 6 |
| Sticky GLM, trained start | starts from its saved weights; learning on | new |
| Sticky GLM, frozen | saved weights; learning step set to zero | new |
| Flagship, as run | nothing | reused from milestone 6 |
| Flagship, no history | both injected tendencies set to zero | new |
| Flagship, no guesses | guess rate set to zero | new |
| Flagship, no carried state | recurrent state reset before every trial; position in session held at one half | new |
| Bayesian observer, as run | nothing | reused from milestone 6 |

Lesions are made through configuration values or in the runner. No agent
source file is edited. The frozen sticky GLM is a fixed logistic rule with a
one-trial repeat term, which the `history` model contains exactly; it is the
within-agent negative reference.

## Decision rules

Per unit and seed, over its 43 agent-animals, with 99% bootstrap intervals
over agent-animals (10,000 resamples), δ = 0.001 as in milestone 6.

For T, P, B and R separately:

- **present:** the lower bound exceeds δ.
- **absent:** the upper bound is below δ.
- **unresolved:** anything else.

Each unit and seed then gets one reading, the first of these that applies:

1. **slow side bias:** B present and R absent.
2. **slow state, more than a side bias:** P present and R present.
3. **no gain:** T absent, P not present, B not present.
4. **form only:** T present, P absent, B absent.
5. **unresolved:** anything else.

Reading 2 does not say there is no side bias in the mix; it says a side bias
alone does not account for the gain.

Per unit, the reading is the one shared by at least four of its five seeds;
otherwise "mixed", with all five shown.

A cause is **identified** for an agent when its as-run unit has a reading
other than "no gain", "unresolved" or "mixed", and exactly one of its lesions
changes that reading to "no gain". If several lesions do, or none does, the
report says so and names no cause.

## Method check before any agent is fitted

Synthetic players on the 43 confirmation schedules, 43 per set, through the
full analysis including the two new models. No agent is fitted until all
parts pass.

| Player | What it has | Must read |
|---|---|---|
| History only | trial history, nothing slow, logistic form | no gain |
| Drift and history | a slowly drifting side bias (as in milestone 6) | slow side bias |
| Sensitivity states | two lasting states, one that uses the stimulus and one that ignores it (about a quarter of trials); no side bias | slow state, more than a side bias |
| Form only | nothing slow; history at three times the usual strength, switched off in proportion to contrast, and 5% random guesses | form only |

Each synthetic cohort must also meet the conditions on the run below.

Two further parts:

- **Reuse is exact.** Refitting `history` and `switching_history` on the
  reused milestone 6 rollouts must reproduce the milestone 6 value of T for
  every seed to within 10⁻⁹.
- **Lesions are exact.** With every lesion switched off, the runner must
  reproduce a milestone 6 rollout trial for trial, for one schedule of the
  sticky GLM and one of the flagship.

If the check fails on the confirmation schedules after the freeze, the study
stops and the failure is the result.

## Conditions on the run

Per unit and seed. If one fails, that seed's numbers are reported and no
reading is drawn from them.

- At most 2% of selected fits report non-convergence, the new models
  included.
- Accuracy at full contrast is at least 0.8.

If the Bayesian observer or the frozen sticky GLM reads anything but
"no gain", no agent reading is trusted.

## Reported without a reading

- M, and the drift quantity `history` − `drift_history`, per unit and seed.
- Mean held-out loss of every model.
- From the fitted `switching_history` of each unit: how long states last, and
  how the states differ in contrast sensitivity, side bias and repeat
  weights.

## What each outcome will be taken to mean

- **Form only (either agent):** the agent has no slow state, and its
  milestone 6 reading of F1 as "present" was produced by the form of its
  choices. The switching half of fingerprint F1 should be replaced by P, and
  a side bias should be claimed only where R is absent.
- **Slow state, more than a side bias:** a switching gain can come from slow
  changes in sensitivity or in history weights. The mice's switching gain
  (0.0123) then cannot be assumed to be a side bias until it is decomposed
  the same way.
- **Slow side bias in an agent:** unexpected. The lesions should say which
  part produces it.
- **A negative reference reads anything but "no gain":** the analysis reads
  structure into a player that has none, and no reading is trusted.
- **Everything unresolved:** the gain is too small to decompose at this
  sample size, and that is reported.

In every case the mouse result of milestone 5 stands as stated: it rests
mainly on the drift form, which milestone 6 found to be zero in all agents
and which stayed at zero for every synthetic player without a drifting bias.
What may change is how the switching form is read. Applying these quantities
to mice would be a separate, exploratory protocol.

## Limits

- Exploratory; one analyst; internal freeze only; written after the result
  it explains.
- The reading rules were shaped on four synthetic players over three dry
  runs. They are not shown to be right for players unlike these.
- A mild slow state is below what this study can read: a low state at 0.35 of
  full sensitivity gave a persistence gain of 0.0011, unresolved.
- The explanations were chosen by reading the agents' code. A cause outside
  the lesions listed would be missed.
- Three states and one alternative for each explanation. A slow state of a
  kind none of these models can express would be missed.
- "Absent" is defined by δ, not by proof of zero. The gains at issue are only
  two to eight times δ.
- The frozen sticky GLM uses weights saved from earlier training under a
  different choice rule; its repeat weight is small.
- Lesions change the agents' accuracy and response times as well as the part
  removed.
- Nothing here concerns animals.

## Stages

One script, written and tested without fitting any agent:

```bash
python -m scripts.state_decomposition --stage plan       # hashes this file, the code, the agents, the schedules and the reused rollouts
python -m scripts.state_decomposition --stage check      # synthetic players, reuse and lesion checks; no new agent fit
python -m scripts.state_decomposition --stage rollout    # lesioned agents play the schedules; prints no behaviour
python -m scripts.state_decomposition --stage run        # fits; prints no score
python -m scripts.state_decomposition --stage summarize  # written once
```

Outputs go to a new local directory, `runs/state_decomposition_v1`. Portable
copies of the result go under `docs/results/`.
