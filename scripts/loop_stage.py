"""Start and watch the long stages of a loop study, inside the budget the owner approved.

    python -m scripts.loop_stage queue
    python -m scripts.loop_stage start <item> <label> scripts.<module> [stage arguments ...]
    python -m scripts.loop_stage status <item>

`start` returns at once; the stage runs detached, so it outlives the session
that started it. One stage runs at a time. The time of every stage counts
against `budget_hours` of the queue item, and a stage that runs past the
budget is ended. Rules live in `docs/loop/CHARTER.md`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = "docs/loop/QUEUE.md"
MODULE = r"scripts\.(?!loop_)[a-z][a-z0-9_]*"
LABEL = r"[a-z][a-z0-9_]*"
THREADS = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "MPLBACKEND": "Agg"}


def queue_items(text: str) -> dict[str, dict[str, str]]:
    """Queue items by id, each with its `- key: value` lines."""
    items: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = items.setdefault(line[3:].strip(), {})
        elif current is not None and (found := re.match(r"- (\w+):\s*(.*)", line)):
            current[found[1]] = found[2].strip()
    return items


def approved(root: Path) -> dict[str, float]:
    """Budget in hours of every approved item, in queue order."""
    return {name: float(item["budget_hours"]) for name, item in queue_items((root / QUEUE).read_text()).items()
            if item.get("approved") == "yes" and "budget_hours" in item}


def _folder(root: Path, item: str) -> Path:
    return root / "runs" / f"loop_{item}"


def _records(root: Path, item: str) -> list[dict]:
    path = _folder(root, item) / "stages.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def status(root: Path, item: str, now: float | None = None) -> dict:
    """Stages of one item, the stage still running if any, and the hours used."""
    now = time.time() if now is None else now
    stages: dict[str, dict] = {}
    for record in _records(root, item):
        stages.setdefault(record["id"], {}).update(record)
    running, used = None, 0.0
    for stage in stages.values():
        if "seconds" in stage:
            used += stage["seconds"]
        elif _alive(stage["pid"]):
            running, stage["state"] = stage["label"], "running"
            used += now - stage["start"]
        else:
            log = _folder(root, item) / "logs" / f"{stage['id']}.log"
            stage["state"] = "interrupted"
            used += max(0.0, (log.stat().st_mtime if log.exists() else stage["start"]) - stage["start"])
    budget = approved(root).get(item)
    return {"item": item, "approved": budget is not None, "budget_hours": budget, "seconds_used": used, "hours_used": round(used / 3600, 2),
            "running": running, "stages": list(stages.values())}


def start(root: Path, item: str, label: str, module: str, arguments: list[str]) -> dict:
    """Start one detached stage, or raise with the reason it may not start."""
    budgets = approved(root)
    if item not in budgets:
        raise PermissionError(f"{item} is not approved in {QUEUE}")
    if not re.fullmatch(MODULE, module) or not re.fullmatch(LABEL, label):
        raise ValueError("a stage is a module under scripts/ (not a loop tool) with a plain lower-case label")
    busy = [name for name in budgets if status(root, name)["running"]]
    if busy:
        raise RuntimeError(f"a stage of {busy[0]} is still running; one stage runs at a time")
    left = budgets[item] * 3600 - status(root, item)["seconds_used"]
    if left <= 0:
        raise RuntimeError(f"the budget of {budgets[item]} hours for {item} is used up")
    logs = _folder(root, item) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stage = f"{len(_records(root, item)) // 2 + 1:02d}_{label}"
    while (logs / f"{stage}.log").exists():
        stage += "x"
    with open(logs / f"{stage}.log", "w") as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_supervise", str(root), item, stage, label,
                                  str(left), module, *arguments], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 cwd=root, start_new_session=True)
    return {"item": item, "stage": stage, "supervisor_pid": child.pid, "seconds_left": round(left), "log": str(logs / f"{stage}.log")}


def _append(root: Path, item: str, record: dict) -> None:
    with open(_folder(root, item) / "stages.jsonl", "a") as out:
        out.write(json.dumps(record) + "\n")


def supervise(root: Path, item: str, stage: str, label: str, left: float, module: str, arguments: list[str]) -> int:
    """Run one stage to its end or to the end of the budget, and record both ends."""
    began = time.time()
    _append(root, item, {"id": stage, "label": label, "module": module, "arguments": arguments, "pid": os.getpid(), "start": began})
    command = [sys.executable, "-m", module, *arguments]
    if shutil.which("caffeinate"):
        command = ["caffeinate", "-i", "-s", *command]
    child = subprocess.Popen(command, cwd=root, env=os.environ | THREADS | {"PYTHONPATH": str(root)}, start_new_session=True)
    try:
        code: int | str = child.wait(timeout=left)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait()
        code = "budget"
    _append(root, item, {"id": stage, "end": time.time(), "seconds": time.time() - began, "exit": code})
    return 0 if code == 0 else 1


def main(argv: list[str]) -> int:
    if len(argv) >= 7 and argv[0] == "_supervise":
        return supervise(Path(argv[1]), argv[2], argv[3], argv[4], float(argv[5]), argv[6], argv[7:])
    try:
        if argv == ["queue"]:
            result: object = {"approved": approved(ROOT), "items": queue_items((ROOT / QUEUE).read_text())}
        elif len(argv) == 2 and argv[0] == "status":
            result = status(ROOT, argv[1])
        elif len(argv) >= 4 and argv[0] == "start":
            result = start(ROOT, argv[1], argv[2], argv[3], argv[4:])
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except (PermissionError, ValueError, RuntimeError) as error:
        print(f"Not started: {error}.", file=sys.stderr)
        return 3
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
