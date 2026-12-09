"""The loop checkout cannot push, and `verify` notices when a guard is missing."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import loop_setup
from scripts.loop_setup import NO_PUSH, SETTINGS, create, verify


def git(folder: Path, *arguments: str) -> str:
    done = subprocess.run(["git", "-C", str(folder), *arguments], capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.fixture()
def main(tmp_path: Path) -> Path:
    """A small repository that stands in for the main checkout, with a pretend GitHub remote."""
    folder = tmp_path / "main"
    for name in ("scripts/loop_guard.py", "docs/loop/settings.loop.json"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(loop_setup.ROOT / name, folder / name)
    (folder / "docs/results").mkdir()
    (folder / "runs/old_run").mkdir(parents=True)
    (folder / ".gitignore").write_text("runs/\n.claude/settings.local.json\n")
    git(folder, "init", "--quiet", "--initial-branch", "main")
    git(folder, "add", ".")
    git(folder, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "--quiet", "-m", "start")
    git(folder, "remote", "add", "origin", "https://example.com/owner/repo.git")
    return folder


def test_create_makes_a_checkout_that_cannot_push(main: Path, tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    result = create(main, loop)
    assert result["ready"], result
    assert git(loop, "remote", "get-url", "--push", "origin") == NO_PUSH
    assert git(loop, "remote", "get-url", "origin") == str(main)
    assert (loop / "runs").resolve() == (main / "runs").resolve()
    assert str(loop.resolve()) in json.loads((loop / SETTINGS).read_text())["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    pushed = subprocess.run(["git", "-C", str(loop), "push", "origin", "main"], capture_output=True, text=True)
    assert pushed.returncode != 0
    assert git(loop, "status", "--short") == ""


def test_create_refuses_an_existing_folder_and_a_loop_checkout(main: Path, tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    create(main, loop)
    with pytest.raises(RuntimeError, match="already exists"):
        create(main, loop)
    with pytest.raises(RuntimeError, match="loop checkout"):
        create(loop, tmp_path / "second")


def test_the_main_checkout_is_not_ready(main: Path) -> None:
    result = verify(main)
    assert not result["ready"] and not result["checks"]["push address is disabled"]


@pytest.mark.parametrize("damage,check", [
    (lambda loop: git(loop, "remote", "set-url", "--push", "origin", "https://example.com/x.git"), "push address is disabled"),
    (lambda loop: git(loop, "remote", "add", "other", "https://example.com/x.git"), "one remote, named origin"),
    (lambda loop: (loop / SETTINGS).unlink(), "settings file is present and well formed"),
    (lambda loop: (loop / SETTINGS).write_text(
        (loop / SETTINGS).read_text().replace('"onFailure": "block"', '"onFailure": "continue"')), "guard hook covers every tool and fails closed"),
    (lambda loop: (loop / SETTINGS).write_text(
        (loop / SETTINGS).read_text().replace('"dontAsk"', '"bypassPermissions"')), "commands outside the allowed list are refused"),
    (lambda loop: (loop / "scripts/loop_guard.py").write_text("raise SystemExit(0)\n"), "guard blocks a push"),
    (lambda loop: (loop / "runs").unlink(), "run data is reachable"),
])
def test_verify_notices_each_missing_guard(main: Path, tmp_path: Path, damage, check: str) -> None:
    loop = tmp_path / "loop"
    create(main, loop)
    damage(loop)
    result = verify(loop)
    assert not result["ready"] and result["checks"][check] is False


def test_the_stop_file_is_reported_and_does_not_fail_verify(main: Path, tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    create(main, loop)
    (loop / "docs/loop/STOP").write_text("")
    result = verify(loop)
    assert result["stop_file_present"] and result["ready"]
