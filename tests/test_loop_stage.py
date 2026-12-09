"""Loop stages start only for approved items, one at a time, inside the budget."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from scripts import loop_stage
from scripts.loop_stage import approved, queue_items, start, status

QUEUE = """# Queue

## Q1-demo

- approved: yes
- budget_hours: 0.01
- question: a question
  that runs over two lines

## Q2-later

- approved: no
- budget_hours: 5

## Q3-no-budget

- approved: yes
"""


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    (tmp_path / "docs/loop").mkdir(parents=True)
    (tmp_path / "docs/loop/QUEUE.md").write_text(QUEUE)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/__init__.py").write_text("")
    (tmp_path / "scripts/quick.py").write_text("import os, sys\nprint('ran', sys.argv[1:], os.environ['OMP_NUM_THREADS'])\n")
    (tmp_path / "scripts/slow.py").write_text("import time\ntime.sleep(60)\n")
    (tmp_path / "scripts/broken.py").write_text("raise SystemExit(4)\n")
    return tmp_path


def wait(root: Path, item: str = "Q1-demo") -> dict:
    for _ in range(200):
        now = status(root, item)
        if now["stages"] and not now["running"] and all("exit" in stage for stage in now["stages"]):
            return now
        time.sleep(0.05)
    raise AssertionError("stage did not end")


def test_queue_is_parsed_and_only_approved_items_with_a_budget_count(root: Path) -> None:
    items = queue_items(QUEUE)
    assert list(items) == ["Q1-demo", "Q2-later", "Q3-no-budget"]
    assert items["Q1-demo"]["question"] == "a question"
    assert approved(root) == {"Q1-demo": 0.01}


def test_every_item_in_the_real_queue_is_complete() -> None:
    items = queue_items((loop_stage.ROOT / loop_stage.QUEUE).read_text())
    assert items
    for item in items.values():
        assert item["approved"] in {"yes", "no"} and float(item["budget_hours"]) > 0
        assert {"question", "may_use", "done_when"} <= set(item)


def test_a_stage_runs_detached_and_is_recorded(root: Path) -> None:
    began = start(root, "Q1-demo", "run", "scripts.quick", ["--stage", "run"])
    done = wait(root)
    assert done["stages"][0]["exit"] == 0 and done["stages"][0]["label"] == "run"
    assert "ran ['--stage', 'run'] 1" in Path(began["log"]).read_text()
    assert 0 < done["seconds_used"] < 30
    assert start(root, "Q1-demo", "run", "scripts.quick", [])["stage"].startswith("02_")
    wait(root)


def test_a_failing_stage_records_its_exit_code(root: Path) -> None:
    start(root, "Q1-demo", "check", "scripts.broken", [])
    assert wait(root)["stages"][0]["exit"] == 4


@pytest.mark.parametrize("item,label,module,error", [
    ("Q2-later", "run", "scripts.quick", PermissionError), ("Q9-unknown", "run", "scripts.quick", PermissionError),
    ("Q3-no-budget", "run", "scripts.quick", PermissionError), ("Q1-demo", "run", "scripts.loop_setup", ValueError),
    ("Q1-demo", "run", "os", ValueError), ("Q1-demo", "run", "scripts.quick; rm -rf x", ValueError),
    ("Q1-demo", "Run It", "scripts.quick", ValueError),
])
def test_stages_that_may_not_start(root: Path, item: str, label: str, module: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        start(root, item, label, module, [])
    assert not (root / "runs").exists()


def test_one_stage_at_a_time_and_the_budget_ends_a_long_stage(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop_stage, "approved", lambda _root: {"Q1-demo": 1.5 / 3600})
    start(root, "Q1-demo", "rollout", "scripts.slow", [])
    time.sleep(0.4)
    assert status(root, "Q1-demo")["running"] == "rollout"
    with pytest.raises(RuntimeError, match="still running"):
        start(root, "Q1-demo", "run", "scripts.quick", [])
    assert wait(root)["stages"][0]["exit"] == "budget"
    with pytest.raises(RuntimeError, match="used up"):
        start(root, "Q1-demo", "run", "scripts.quick", [])


def test_a_stage_whose_supervisor_died_reads_interrupted(root: Path) -> None:
    folder = root / "runs/loop_Q1-demo"
    folder.mkdir(parents=True)
    (folder / "stages.jsonl").write_text('{"id": "01_run", "label": "run", "pid": 999999, "start": 100.0}\n')
    now = status(root, "Q1-demo")
    assert now["running"] is None and now["stages"][0]["state"] == "interrupted"
