# Research plan — November 2026: slow state before trial history

This plan replaces the [September 2026 plan](archive/RESEARCH_PLAN_2026-09.md),
which is archived unchanged. Completed results keep their own dated reports.

## Why the direction changes

The September plan asked whether previous stimulus strength modulates the
effect of the previous outcome on the next choice. That question has been taken
as far as the current data allow:

- The effect replicated on a reserved cohort, and it is small
  ([result](REPLICATION_RESULT.md)).
- It shrinks under longer-history and side-bias controls
  ([competing history](COMPETING_HISTORY.md), [bias controls](BIAS_HISTORY.md)).
- Split by outcome, most of its reward half disappears under those controls
  ([outcome split](OUTCOME_SPLIT.md)).
- Generative models could not separate trial history from slow drift or state
  switching, and the recovery study failed its gate. The report named more
  within-animal data as the remedy ([generative comparison](GENERATIVE_COMPARISON.md)).

Two things are new. First, the [deep development reference](DEEP_REFERENCE_PROTOCOL.md)
now holds 21 to 103 sessions per mouse for 72 mice, against about 1.4 before.
Second, the [first look](DEEP_EXPLORATION.md) at it suggests that the largest
structure in the behaviour is slow: side preference lasting many trials, stable
differences between animals, and within-session changes in speed. Trial-to-trial
outcome effects are small beside it.

Continuing to refine a 10⁻³ nats/trial effect while the dominant structure is
unmodelled is the wrong order of work.

## Question

**How much of a mouse's choice behaviour in this task is explained by slowly
changing latent state, and what remains for trial history once that state is
modelled within each animal?**

"State" is a hypothesis about structure in the data, not an assumed fact.
Mice alternating between engaged and biased states in this task has been
reported before ([Ashwood et al., 2022](https://www.nature.com/articles/s41593-021-01007-z));
the project makes no novelty claim for it.

## Explicit alternatives

Each must be fitted with the same information access and scored on the same
held-out sessions of the same animals.

1. **Fixed animal.** A per-animal psychometric curve and constant side bias.
2. **Fixed animal plus trial history.** Adds outcome-dependent choice history.
3. **Continuous drift.** Side bias and sensitivity change smoothly in time.
4. **Discrete states.** The animal switches between a few response modes.
5. **Drift or states, plus trial history.**

The exploration favours 3–5 over 1–2, but it fitted none of them. A result in
which model 2 predicts held-out sessions as well as 3–5 would refute the new
direction, and would be reported as such.

## Milestones and gates

Each milestone has a written protocol before its analysis runs. A milestone
that fails its gate stops the sequence; the failure is the result.

1. **Convert the deep reference.** Turn raw arrays into schema-valid trials per
   session family, reusing the verified wheel-choice coding and omission
   handling. Eligibility and quality rules are written before any outcome is
   examined and never depend on history or state measures.
   *Gate:* converted biased sessions reproduce the source-reconciled reference
   trial for trial on the sessions they share.
   **Done, November 23: gate passed** (3,946 sessions converted; 104 shared
   sessions and 73,383 trials match).
   [Protocol and result](DEEP_CONVERSION_PROTOCOL.md).

2. **Recovery at the new data depth.** Repeat the generative recovery study with
   the real per-animal session counts and task schedules, synthetic responses,
   and the effect sizes observed in development. Include a fitted continuous
   drift model, which the earlier study lacked.
   *Gate:* predeclared false-detection and power thresholds are met for telling
   alternatives 2, 3, 4 and 5 apart. If they are not, no claim about which
   model is right can be made from these data.
   **Run November 24: gate failed on convergence only.** Detection and
   discrimination thresholds were met in every cell; the largest switching
   model did not converge in 3.4–3.9% of fits where no state was simulated
   (limit 2%). Milestone 3 waits for a new dated protocol that changes that
   fit and repeats the check.
   [Protocol and result](WITHIN_ANIMAL_RECOVERY_PROTOCOL.md).
   **Revision 1, November 24: gate passed** on all seven criteria with the
   iteration limit raised to 5,000 and nothing else changed.
   [Revision protocol and result](WITHIN_ANIMAL_RECOVERY_REVISION_PROTOCOL.md).

3. **Within-animal comparison on development mice.** Fit each alternative per
   animal on a fixed subset of its sessions and score the remaining sessions.
   The endpoint, the session split, the number of states and all priors are
   fixed in advance.
   *Gate:* the endpoint and decision rule are frozen and hashed before fitting.
   **Done, November 24 (exploratory).** State detected beyond history, history
   detected beyond state, form unresolved; unchanged in both planned
   sensitivity analyses. State and history largely explain the same variation.
   [Protocol](WITHIN_ANIMAL_COMPARISON_PROTOCOL.md) ·
   [report](WITHIN_ANIMAL_COMPARISON.md).

4. **Predictions that choice models did not use.** If state models win, test
   what they predict about measures they were not fitted to: response time and
   omissions by inferred state, clustering of easy-trial errors, and state
   occupancy across a session and across training.
   *Gate:* each prediction is written with its direction before it is checked.
   **First part done, November 26 (exploratory).** Response time and omissions
   only. Three predictions supported; a block-change lag was below the size of
   interest. Easy-trial error clustering and state occupancy across training
   are not yet examined.
   [Protocol](STATE_PREDICTIONS_PROTOCOL.md) ·
   [report](STATE_PREDICTIONS.md).

5. **Confirmation on untouched animals.** Animals in neither the development
   set nor the completed replication cohort remain unlisted and undownloaded.
   A confirmation protocol with sample size, eligibility and stopping rules is
   frozen before any of them is accessed. Development animals cannot confirm
   anything.
   **Protocol frozen November 27 (code at commit 4472b9a); no animal accessed
   yet.** Hashes of the protocol, code and cohort are in
   [`results/confirmation_freeze_2026-11-27.json`](results/confirmation_freeze_2026-11-27.json).
   43 animals qualify from session metadata held since September (the frame
   saved for the replication; no trial or performance field). Two primary and
   three secondary claims, 99% intervals, one run, no interim look.
   **Run once, November 28–30: all five claims confirmed.** All 43 animals
   were eligible and every run condition held. State beyond history and
   history beyond state both hold in untouched animals, with sizes close to
   development. The omission claim (P3) is confirmed but not robust to
   removing the largest lab. No untouched animals remain for this question.
   [Protocol](CONFIRMATION_PROTOCOL.md) ·
   [report](CONFIRMATION.md).

6. **Consequences for agents.** Only after milestone 3: define state-level
   fingerprints and ask whether any agent reproduces them. Until then no
   architecture is changed to target a state-level result.
   **Protocol frozen December 4 (code at commit 4dbf490); no agent run or
   analysed yet.** Hashes of the protocol, code, agent files and schedules are
   in [`results/agent_fingerprints_freeze_2026-12-04.json`](results/agent_fingerprints_freeze_2026-12-04.json).
   Four fingerprints from the confirmed claims; three existing
   agents play the confirmation animals' schedules and are analysed as the
   mice were.
   **Run once, December 7–8: no agent reproduces the slow state.** The
   drifting state adds nothing beyond history in any of the 15 agent seeds.
   A switching state adds a little in the flagship and the sticky GLM, cause
   not established. The flagship's history dependence is about six times
   the mouse size once a state is allowed for. Its response-time readings
   are not interpretable: the frozen rule read them although the drift form
   found no state. That gap is recorded, not repaired.
   [Protocol](AGENT_STATE_FINGERPRINTS_PROTOCOL.md) ·
   [report](AGENT_STATE_FINGERPRINTS.md).

7. **Sharper analysis.** Decided December 1: milestone 6 keeps the confirmed
   analysis unchanged so that agents and mice are measured the same way; the
   analysis itself is improved afterwards, under its own protocol. Leads, in
   order: separating a latent bias from runs of same-side choices; drift
   against switching; a joint account of choice and response time; state
   carried across sessions. No untouched animals remain, so any new analysis
   of mice is exploratory until new data exist.
   **First study frozen December 9 (code at commit a8476df); no method check
   on the confirmation schedules and no agent run or fitted yet.** Hashes of
   the protocol, code, agent files, schedules and reused milestone 6 rollouts
   are in [`results/state_decomposition_freeze_2026-12-09.json`](results/state_decomposition_freeze_2026-12-09.json).
   Milestone 6 left a weak switching gain in two agents unexplained. The
   study splits that gain into a part that needs no persistence, a part that
   does, and a slow side bias, and tests each agent with one part switched
   off at a time. Agents and synthetic players only; no mouse data. Dry runs
   on synthetic players, made before the freeze, already show that a mismatch
   of form alone, with nothing slow, produces a switching gain of the size
   seen in the agents.
   [Protocol](STATE_DECOMPOSITION_PROTOCOL.md).

## Decision rules

- Advance a richer model only if it improves the frozen held-out measure, the
  animal-level uncertainty supports the improvement, and recovery shows the
  comparison can distinguish it from simpler alternatives.
- State the practically meaningful difference before the comparison, on
  development data only.
- If the simpler model predicts as well, report that and keep the simpler model.
- A failed prediction is recorded with the same prominence as a successful one.
  The [outcome split](OUTCOME_SPLIT.md) is the current example.

## Standing rules

- Every analysis is labelled exploratory or confirmatory before it runs.
- Existing run directories, the adopted reference, the reconciled candidate and
  the frozen replication are never overwritten. New work goes to new paths.
- Inputs, code and plans are hashed; portable snapshots of every reported
  number go under `docs/results/`.
- Session families are not pooled without a stated reason.
- Software lesions and model fits do not establish mechanisms in animals.

## Open items carried forward

- The adopted reference still contains those 16 variant sessions. Rebuilding it
  is a dated provenance decision, to be taken with milestone 1.
- 21 of the 45 replication animals come from one lab; cross-lab generalization
  of the replicated effect remains untested.

## Deferred

The evidence-dependent history effect is not pursued further on its own; it
returns as a term inside alternative 5. Scalar sweeps, new control circuits,
the adaptive controller, PRL transfer and DMS expansion stay paused. Existing
CLI arguments, schema keys, paths and defaults remain stable, and historical
scripts stay in place.

## Scientific basis

[The IBL task paper](https://elifesciences.org/articles/63711) separates
sensory, choice-history and block contributions.
[Ashwood et al.](https://www.nature.com/articles/s41593-021-01007-z) describe
discrete engaged and biased states in the same task.
[Roy et al.](https://pubmed.ncbi.nlm.nih.gov/33412101/) describe continuous
drift of psychophysical weights during learning.
[Lak et al.](https://elifesciences.org/articles/49834) motivate
difficulty-dependent outcome effects and the following-trial control.
[Wilson and Collins](https://elifesciences.org/articles/49547) motivate
recovery checks before interpretation.
