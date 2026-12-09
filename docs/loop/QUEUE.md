# Research loop queue

Only the owner changes this file. The loop runs an item only when its line
reads `approved: yes`. It takes approved items from the top down, one at a
time. Every item below is a proposal until the owner approves it.

Each item needs these lines: `approved`, `budget_hours`, `may_use` and
`done_when`. The rules in the [charter](CHARTER.md) apply to every item.

## Q1-drift-against-switching

- approved: no
- proposed: 2026-12-09
- budget_hours: 12
- question: Can the analysis tell a drifting side bias from an on-off side
  bias, at the strength seen in mice?
- why: The mouse result rests on the drift form. The plan lists drift against
  switching as the next open lead. This item tests the method, not the mice.
- may_use: synthetic players on the 43 confirmation schedules and the
  development schedules; the existing within-animal models.
- may_not_use: mouse choices; any agent.
- done_when: a frozen protocol, a result that reads each synthetic player, and
  an audited report.

## Q2-positive-control-agent

- approved: no
- proposed: 2026-12-09
- budget_hours: 16
- question: If a slow drifting side bias is added to the sticky GLM from the
  outside, does the agent show the four mouse fingerprints at mouse size?
- why: Milestone 6 found that no existing agent has the slow state. This asks
  whether the fingerprints can be produced at all by the simplest addition.
- note: The research plan keeps new control circuits paused. This item wraps
  an agent from a script and edits no agent source, but approving it is a
  decision about that pause.
- may_use: the sticky GLM, wrapped from the study's own script; the frozen
  milestone 6 analysis; the 43 confirmation schedules.
- may_not_use: mouse choices; any change under `agents/` or `envs/`.
- done_when: a frozen protocol, a result with the milestone 6 readings for the
  wrapped agent, and an audited report.
