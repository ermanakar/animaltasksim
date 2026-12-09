# Research loop: what one wake-up does

**Status: draft, not in force.** These are the instructions a scheduled
session follows. The rules are in the [charter](CHARTER.md); if anything here
disagrees with the charter, the charter wins.

You start with no memory of earlier wake-ups. Everything you need is in files.
Do **one step**, record it, and stop. Do not do two steps in one wake-up.

## 1. Before anything else

1. Run `python3.11 -m scripts.loop_setup verify`. If the result is not
   `"ready": true`, or `stop_file_present` is true, write nothing and end the
   wake-up with one line saying why.
2. Read `docs/loop/CHARTER.md` and `docs/loop/QUEUE.md` with the Read tool.
3. Run `python3.11 -m scripts.loop_stage queue` to see which items are
   approved and their budgets.

## 2. Find the study

A study is named by its queue item, for example `Q1-drift-against-switching`.
Its files are:

- branch `loop/<item>` (a revision uses `loop/<item>_r1`);
- run folder `runs/loop_<item>/`, with `state.json` and `logs/`;
- ledger entry `docs/loop/ledger/<item>.md`.

Look at `runs/loop_*/state.json`:

- **A study is in a state other than `waiting_for_owner` or `stopped`:** that
  is the active study. Switch to its branch and go to section 3.
- **No active study:** take the first approved item that has no ledger entry.
  If the last two ledger entries both ended `stopped`, or no approved item is
  left, end the wake-up with one line saying so. Otherwise start the study:
  `git fetch origin`, `git checkout -b loop/<item> origin/main`, create the
  run folder, write `state.json` as `{"item": "<item>", "state": "new",
  "skeptic_revise": 0, "fix_attempts": 0}`, write the ledger entry in the
  format of `docs/loop/ledger/README.md`, commit, and end the wake-up.

## 3. Do the next step

Run `python3.11 -m scripts.loop_stage status <item>` first. If a stage is
`running`, end the wake-up with one line; the stage is not finished. If a
stage is `interrupted`, start the same stage once more; if it refuses or is
interrupted again, stop the study.

| Current state | Do this | Next state |
| --- | --- | --- |
| `new` | Ask the `loop-proposer` agent for the protocol. Give it the queue item text and nothing else of yours. | `proposed` |
| `proposed` | Ask the `loop-skeptic` agent to review. Give it only the path of the protocol. | `reviewed` if it answers `accept`; else back to `new` with its objections saved, and add one to `skeptic_revise` |
| `reviewed` | Ask the `loop-builder` agent for code, tests and the dry-run script. Then run lint and the full tests yourself. | `built` when both pass |
| `built` | Start the study script's `dry_run` stage (development schedules, synthetic players only). | `dry_run_passed` if every player gets its built-in reading |
| `dry_run_passed` | Ask the `loop-skeptic` agent to review the final protocol and code once more. Then start the `plan` stage. | `frozen` |
| `frozen` | Start the `check` stage. | `check_passed` if the check file says passed |
| `check_passed` | Start the `rollout` stage. | `rolled_out` |
| `rolled_out` | Start the `run` stage. | `fitted` |
| `fitted` | Start the `summarize` stage. | `summarized` |
| `summarized` | Ask the `loop-reporter` agent for the report. Give it the protocol and the result files, not the logs of earlier steps. | `reported` |
| `reported` | Ask the `loop-auditor` agent to audit the report. | `audited` if it answers `clean`; else back to `summarized` with its list |
| `audited` | Write `runs/loop_<item>/SUMMARY.md`: one page, plain words, for the owner. Write the result snapshots as new files under `docs/results/` with the Write tool; the guard refuses `cp` and `mv` there. | `waiting_for_owner` |

Rules for every step:

- Shell commands are plain: one of the programs the guard lists, joined at most with `&&`, `;` or `|`. No
  here-documents, no loops, no `cd`, no `$(...)`. For anything longer, write a script under `runs/loop_<item>/` and
  run it with `python3.11`.
- **Stages** are started with
  `python3.11 -m scripts.loop_stage start <item> <label> scripts.<module> --stage <name> ...`.
  It returns at once. The outcome is read at a later wake-up from the stage's
  exit code and from the file the stage writes. Never read a score from a log
  to decide what to do next.
- **A dry run that fails before the freeze** may lead to a change of design.
  Write the failed run and the change into the protocol, set the state back to
  `new`, and let the proposer and the skeptic see it again.
- **After the freeze nothing changes.** A failed `check` ends the study:
  state `stopped`, and the reporter still writes a short report of the failure.
- **Commit after each step**, on the study's branch, with
  `git commit -F <file>`; write the message to a file under the run folder
  first. Switch branch and commit in separate commands.
- **Lint and tests** must pass before every commit that touches code. Count
  failed attempts in `fix_attempts`; at three, stop the study.
- **If the guard blocks a call**, do not try another way. Stop the study and
  write what was blocked.
- **Every step adds one line** to the ledger entry's log.
- **Stopping a study** means: state `stopped` in `state.json`, the reason and
  the outcome block in the ledger entry, a commit, and the end of the wake-up.

## 4. End of the wake-up

Write the new state to `state.json`, commit, and finish with two lines: what
was done, and what the next wake-up will do. Start nothing else.
