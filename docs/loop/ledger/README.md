# Research loop ledger

One file per study, named `<study>.md`, written when the study starts. A file
is never removed, and earlier lines in it are never changed. Lines are only
added. This is the record of every study the loop began, including those that
stopped or found nothing.

No study has been started.

## Entry format

```markdown
# <study>

- queue item: <id from QUEUE.md>
- started: <date>
- branch: loop/<study>
- run folder: runs/loop_<study>/
- protocol: docs/<NAME>_PROTOCOL.md

## Log

- <date> <state>: <one line on what was done, and by which role>

## Outcome

- ended: <date>
- state: waiting_for_owner | stopped
- reason, if stopped: <one line>
- revisions: <0 or 1>
- stage hours used: <number> of <budget>
- expectations that held: <n> of <m>
```
