# Confirmation on untouched animals — result, November 30, 2026

Milestone 5 of the [research plan](RESEARCH_PLAN.md), run under the
[protocol](CONFIRMATION_PROTOCOL.md) frozen on November 27. The protocol file
is unchanged since the freeze (its hash is in
[`results/confirmation_freeze_2026-11-27.json`](results/confirmation_freeze_2026-11-27.json)),
so the result is reported here.

**Status: confirmatory, internally frozen.** One analysis, run once, on
animals whose trials the project had never downloaded. It is not an external
preregistration and not an independent experiment.

## Short version

All four conditions on the run held, and all five claims read **confirmed**
at the 99% level.

- **C1 confirmed.** A slow latent state improves held-out prediction beyond
  trial history.
- **C2 confirmed.** Trial history improves it beyond the state.
- **P1 confirmed.** Choices towards the side the state favours are faster.
- **P2 confirmed.** A stronger lean goes with slower responses.
- **P3 confirmed, not robust.** The state leans more strongly before omitted
  trials, but the reading is lost without the largest lab.

Effect sizes are close to the development estimates. None is clearly smaller.

## What was run

| Step | Date | Outcome |
|---|---|---|
| Freeze (`cohort`, `plan`) | November 27 | 43 animals, 855 sessions, eight labs; code at commit 4472b9a |
| `download` | November 28 | 855 of 855 sessions cached; one failed with a server error and succeeded on retry of the same session id |
| `convert` | November 28 | 43 of 43 animals eligible, 833 sessions of at least 150 trials |
| `check` | November 29 | synthetic method check passed its gate |
| `run` | November 29 | finished; no score printed |
| `summarize` | November 30 | written once |

No animal or session was replaced. 578,035 committed trials were scored;
528,336 trials had a usable response time, with 1,219 usable omissions and
9,448 block changes.

Two practical notes that do not touch a hashed file: the download ran as three
parallel shards plus one retry pass, and two packages the runner imports
(pydantic, matplotlib) were added to the separate acquisition environment
before the download.

## Conditions on the run

| Condition | Limit | Observed | Met |
|---|---|---|---|
| Eligible animals | at least 30 | 43 | yes |
| Selected fits not converged | at most 2% | 0% | yes |
| Change in held-out score with 81 states | at most 2 × 10⁻⁴ | 1.5 × 10⁻⁴ | yes |
| Synthetic method check on confirmation schedules | gate passed | passed | yes |

### Method check on synthetic animals

43 synthetic animals per set on the confirmation schedules; 95% intervals, as
in its own protocol. No real response time was read.

| | Null set (nothing planted) | Effect set (planted) |
|---|---|---|
| P1 | 0.0007 [−0.0034, 0.0047], not supported | −0.0593 [−0.0640, −0.0549], supported (true −0.06) |
| P2 | −0.0006 [−0.0132, 0.0114], not supported | 0.0322 [0.0203, 0.0419], supported (true 0.06) |
| P3 | 0.0003 [−0.0083, 0.0089], not supported | 0.0427 [0.0324, 0.0533], supported |
| D1 | 0.0007 [−0.0029, 0.0042], not supported | 0.0018 [−0.0014, 0.0051], not supported (none planted) |

As in development, a planted P2 effect was recovered at about half its size.

## Claims

Equal-animal means with 99% bootstrap intervals over animals (10,000
resamples). Scores are nats per committed trial on held-out sessions.

### Primary (δ = 0.001)

| | Contrast | Estimate [99%] | Animals with a gain | Reading |
|---|---|---|---|---|
| **C1** | `history` − `drift_history` | 0.0179 [0.0136, 0.0225] | 43 of 43 | **confirmed** |
| | `history` − `switching_history` | 0.0123 [0.0086, 0.0161] | 40 of 43 | |
| **C2** | `drift` − `drift_history` | 0.0096 [0.0067, 0.0130] | 42 of 43 | **confirmed** |
| | `switching` − `switching_history` | 0.0112 [0.0071, 0.0161] | 40 of 43 | |

### Secondary (size of interest 0.02)

| | Measure | Estimate [99%] | Animals in predicted direction | Reading |
|---|---|---|---|---|
| **P1** | choice × b̂ on log response time | −0.074 [−0.107, −0.042] | 37 of 43 | **confirmed** |
| **P2** | \|b̂\| on log response time | 0.179 [0.119, 0.240] | 37 of 43 | **confirmed** |
| **P3** | adjusted \|b̂\|, omitted − committed | 0.097 [0.029, 0.165] | 21 of 26 | **confirmed, not robust** |

P3 uses the 26 animals with at least ten usable omissions.

## Sensitivity analyses

| | Without the largest lab (20 animals) | Chronological split | 95% intervals |
|---|---|---|---|
| C1 | confirmed: 0.0175 [0.0100, 0.0258]; 0.0118 [0.0062, 0.0182] | confirmed: 0.0225 [0.0159, 0.0306]; 0.0114 [0.0064, 0.0173] | confirmed |
| C2 | confirmed: 0.0137 [0.0091, 0.0192]; 0.0171 [0.0111, 0.0250] | confirmed: 0.0093 [0.0061, 0.0130]; 0.0109 [0.0076, 0.0144] | confirmed |
| P1 | confirmed: −0.074 [−0.127, −0.030] | — | confirmed |
| P2 | confirmed: 0.196 [0.106, 0.294] | — | confirmed |
| P3 | **not confirmed**: 0.034 [−0.086, 0.154], 10 animals | — | confirmed |

Under the protocol's rule a claim whose reading changes is reported as not
robust. That applies to P3 only. Without the largest lab ten animals remain
with enough omissions, which cannot separate "absent elsewhere" from "too few
events"; the protocol stated this weakness of P3 in advance.

## Development and confirmation side by side

95% intervals for both, since the development reports used 95%.

| | Development (71 animals) | Confirmation (43 animals) |
|---|---|---|
| State beyond history, drift | 0.0142 [0.0123, 0.0161] | 0.0179 [0.0146, 0.0214] |
| State beyond history, switching | 0.0123 [0.0107, 0.0141] | 0.0123 [0.0095, 0.0152] |
| History beyond state, drift | 0.0109 [0.0097, 0.0122] | 0.0096 [0.0073, 0.0122] |
| History beyond state, switching | 0.0125 [0.0108, 0.0142] | 0.0112 [0.0081, 0.0148] |
| P1 | −0.088 [−0.107, −0.070] | −0.074 [−0.099, −0.051] |
| P2 | 0.133 [0.104, 0.161] | 0.179 [0.133, 0.226] |
| P3 | 0.108 [0.070, 0.146] (57 animals) | 0.097 [0.044, 0.149] (26 animals) |

## Reported without a claim

No reading is drawn from these; the protocol made no claim about them.

- **Form of the state.** `drift_history` − `switching_history` is −0.0056
  [−0.0086, −0.0028] (95%), favouring drift; 31 of 43 animals. The same sign
  holds in the chronological split and without the largest lab. Development
  gave −0.0018 [−0.0032, −0.0005]. This is a lead for a future protocol, not
  a confirmed result.
- **Block-change lag (D1).** −0.018 [−0.028, −0.008] (95%) against −0.024 in
  development; +0.035 on trials 31–50. Again present and again below the 0.05
  set as worth interpreting.
- **Gains over `fixed`.** History 0.062, drift 0.071, switching 0.063.
- **Share of the history gain remaining after state.** 15% after drift
  [13%, 18%], 18% after switching [14%, 22%]. State and history mostly explain
  the same variation, as in development.
- **Best model per animal.** `drift_history` 30, `switching_history` 11,
  `drift` 1, `switching` 1.
- **Fitted drift (quartiles), `drift_history`.** `rho` 0.991, 0.995, 0.998;
  `sd` 0.69, 0.85, 1.03.
- **By lab.** State beyond history (drift) is positive in all eight labs,
  from 0.007 to 0.025. Per-lab values are in the result file.

## What this does and does not show

Read against the outcomes written in the protocol:

- **C1 confirmed:** within mice not used to develop the analysis, a slowly
  changing side bias predicts held-out choices better than trial history
  alone. This is a statement about prediction, not about a named internal
  state. The direction adopted on November 23 generalizes to these animals.
- **C2 confirmed:** trial history is not only a by-product of the slow state.
- **P1, P2 confirmed:** the bias estimated from choices also relates to
  response speed in new animals. This still does not separate "a hidden
  variable" from "the animal is slower during one-sided runs"; the protocol
  did not attempt that.
- **P3:** confirmed on the full cohort, carried largely by one lab's animals,
  and based on 1,219 events in 26 animals. It should be treated as the weakest
  of the five.

Limits, as stated in the protocol and unchanged by the result:

- Internal freeze, one analyst, no external registration.
- The same public dataset, task, rigs and labs as development. About half of
  the animals come from one lab.
- Session metadata of these animals had been held since September.
- The recovery study validated the decision rules on the development
  schedules, not on these shorter ones (median 16 sessions per animal).
- The claims were the ones development favoured.
- Model fits and associations do not establish mechanisms in animals.
- The project now has no untouched animals left for this question.

## Files

- Result: [`results/confirmation_v1.json`](results/confirmation_v1.json)
- Method check: [`results/confirmation_v1_check.json`](results/confirmation_v1_check.json)
- Per-animal scores: [`results/confirmation_v1_subject_scores.csv`](results/confirmation_v1_subject_scores.csv)
- Per-animal state measures: [`results/confirmation_v1_subject_values.csv`](results/confirmation_v1_subject_values.csv)
- Freeze record: [`results/confirmation_freeze_2026-11-27.json`](results/confirmation_freeze_2026-11-27.json)
- Protocol: [CONFIRMATION_PROTOCOL.md](CONFIRMATION_PROTOCOL.md)
