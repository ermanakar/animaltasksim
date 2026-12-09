# Research loop charter

**Status: draft, not in force.** No unattended run has happened. The charter
takes effect only when the owner has merged it, created the loop checkout, and
turned on the schedule. Only the owner changes this file.

## Purpose

Run whole studies from an approved list without the owner present, under the
same discipline as the studies run by hand: the question and the reading rules
are fixed before anything is measured, a failed check is the result, and every
study that was started stays on the record.

The loop does not decide what is worth asking. The owner does, in the
[queue](QUEUE.md). The loop does not publish. The owner does.

## Where it runs

In its own copy of the repository, the *loop checkout*, made by
`python -m scripts.loop_setup create`. Three things keep its work local:

1. The loop checkout has no address to push to. Its only remote is the owner's
   local checkout, and the push address is disabled.
2. A guard, `scripts/loop_guard.py`, checks every tool call before it runs and
   blocks the ones this charter forbids. It carries its own short list of
   programs the loop may start and refuses every other one, along with joined
   commands it cannot read and changes to files outside the loop checkout.
3. The settings ask for a fixed list of allowed commands and never for bypass
   mode. A live drill on December 9 showed that a session can start in another
   mode than its settings ask for, so nothing relies on this third layer.

The guard stops accidents. It does not stop code inside a script file from
writing where it should not, so the first of the three is the one that counts.

## What the loop may do

- Read anything in the checkout.
- Write new protocols, code, tests and reports for the study it is running.
- Run the project's own stages, lint and tests.
- Commit on a branch named `loop/<study>`, in the loop checkout only.
- Write new run folders named `runs/loop_<study>/`.

## What the loop never does

- Push, open or merge a pull request, or use any service outside this machine.
- Change this charter, the queue, the guard, the settings, or the roles.
- Change any file named in a freeze record, any published snapshot under
  `docs/results/`, or any earlier run folder.
- Read mouse data for a new analysis, or change `data/`.
- Change model source under `agents/` or `envs/`. A study may wrap a model
  from its own script, as the lesions in `scripts/state_decomposition.py` do.
- Start a study that is not approved in the queue.
- Run more than one study at a time.

## One study

Each wake-up does one step and stops. The state is kept in
`runs/loop_<study>/state.json`, so an interrupted wake-up costs a delay and
nothing else.

| State | Step that leads to it | Who | Done when |
| --- | --- | --- | --- |
| `proposed` | Draft the protocol | Proposer | Protocol file exists |
| `reviewed` | Try to break the protocol | Skeptic | Review file says `accept` |
| `built` | Write code and tests | Builder | Lint and tests pass |
| `dry_run_passed` | Synthetic players, development schedules only | Runner | Every player gets its built-in reading |
| `frozen` | `plan` stage | Runner | Hashes written |
| `check_passed` | `check` stage | Runner | Check file says passed |
| `rolled_out` | `rollout` stage | Runner | Stage exits clean |
| `fitted` | `run` stage | Runner | Stage exits clean |
| `summarized` | `summarize` stage | Runner | Result written once |
| `reported` | Draft the report | Reporter | Report file exists |
| `audited` | Recompute every number in the report | Auditor | Audit file says `clean` |
| `waiting_for_owner` | Write the one-page summary | Driver | Summary file exists |

A study ends early in the state `stopped`, with the reason written down.

## Roles

Each role is a separate agent with a fresh context and its own tool list,
defined under `.claude/agents/`.

- **Proposer** writes the protocol and the expectations, before any code.
- **Skeptic** is given the protocol and the code, and nothing about what the
  proposer hopes to find. It must name at least one synthetic player with
  nothing real in it that the rules could misread, and one real effect too
  weak for the rules to see. It answers `accept` or `revise`.
- **Builder** writes the code, the tests and the synthetic dry run.
- **Runner** is not an agent. It is the project's staged commands. Pass or
  fail is decided by code.
- **Reporter** writes the report from the result files only.
- **Auditor** recomputes every number in the report from the result files and
  lists each mismatch. One mismatch blocks the report.

## Scientific rules

1. **Protocol before analysis.** Question, quantities, reading rules, run
   conditions and expectations are written before any code for the study.
2. **Freeze before measuring.** The `plan` stage hashes protocol, code and
   inputs. After it, none of them changes.
3. **Changes before the freeze are recorded.** Every failed dry run and the
   change it led to go into the protocol, as in
   `docs/STATE_DECOMPOSITION_PROTOCOL.md`.
4. **A failed check is the result.** The loop does not adjust and retry.
5. **At most one revision.** A revision is a new protocol file with the reason
   stated, as in the recovery study. A study that would need a second one
   stops.
6. **Everything is exploratory.** No untouched animals remain. The loop works
   on models and synthetic players. It makes no claim about mice.
7. **Every study is on the ledger.** One entry per study under
   [`ledger/`](ledger/README.md), written when the study starts and never
   removed, whatever the outcome.
8. **Results are written once.** Existing run folders and snapshots are never
   replaced. New work goes to new paths.
9. **Numbers are audited.** No report reaches the owner before the auditor
   finds it clean.
10. **Expectations are kept.** The report states each recorded expectation
    beside what was found, with the same prominence whether it held or not.

## Stops

The loop stops, writes the reason in the ledger entry, and waits for the owner
when any of these happens:

- The stop file `docs/loop/STOP` exists. The guard then blocks every tool.
- A method check fails. The study is closed as stopped and reported as such.
- The skeptic answers `revise` twice for the same study.
- A study would need a second revision.
- Two studies in a row end stopped.
- A step would need something this charter forbids.
- Lint or tests cannot be made to pass in three attempts.
- The guard blocks a call. The loop does not look for another way to do it.
- The study's compute budget is used up.
- No approved study is left in the queue.

## Budget

Each queue item states its own budget in hours of stage time.
`scripts/loop_stage.py` adds up the time of every stage it has started for a
study, refuses to start one when the budget is used up, and ends a stage that
runs past it.

## What the owner does

- Approves queue items, and may remove an approval at any time.
- Reads the one-page summary of each finished study.
- Fetches the study's branch into the main checkout, and decides whether it is
  pushed, opened as a pull request, and merged.
- Creates or removes the stop file.

## Known limits

- The skeptic is the same model as the proposer and shares its blind spots.
  The owner's review of finished studies is still needed.
- The guard reads command text. It can block harmless commands that contain a
  forbidden word, and it cannot see inside a script file or a `python3.11 -c`
  program. Here-documents, loops and commands inside commands are refused.
- The live drill of December 9 ran in a session started by hand. A session
  started by the scheduler has not been drilled.
- The loop runs only while this computer is awake and the app is open.
- Reading rules shaped on a few synthetic players are not shown to hold for
  players unlike them. Every protocol says which players shaped its rules.
