"""The loop guard blocks what the charter forbids and lets ordinary work through."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import loop_guard
from scripts.loop_guard import bash_reason, decide, frozen_files, relative, write_reason


@pytest.fixture()
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for folder in ("docs/results", "docs/loop", "runs/old_run", "runs/loop_demo", "agents", "scripts"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "docs/results/demo_freeze_2026-01-01.json").write_text(json.dumps({"plan": {
        "protocol": "docs/DEMO_PROTOCOL.md", "protocol_sha256": "x",
        "code_sha256": {"scripts/demo.py": "x"}, "agent_files_sha256": {"runs/old_run/model.pt": "x"},
        "reused_rollouts_sha256": {"flagship_seed42": "x"}}}))
    (tmp_path / "docs/results/demo_v1.json").write_text("{}")
    (tmp_path / "runs/old_run/result.json").write_text("{}")
    monkeypatch.setattr(loop_guard, "_branch", lambda _root: "loop/demo")
    return tmp_path


def bash(command: str, root: Path) -> str | None:
    return decide({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(root)}, root)


def write(path: str, root: Path, tool: str = "Write") -> str | None:
    return decide({"tool_name": tool, "tool_input": {"file_path": path}, "cwd": str(root)}, root)


@pytest.mark.parametrize("command", [
    "git push", "git push origin main", "git -C . push --force", "/usr/bin/git push", "sh -c 'git push origin x'",
    "cd /tmp && git push", "git stash && git push -u origin loop/demo", "git send-pack origin",
    "gh pr create --fill", "gh pr merge 3 --squash", "true; gh api repos/x/y", "git remote set-url --push origin https://x",
    "git remote add up https://x", "git config remote.origin.pushurl https://x", "git config core.hooksPath /tmp/h",
    "curl -s https://example.com", "wget https://example.com", "ssh host ls", "rsync -a . host:/x", "scp a host:b",
    "pip install requests", "python3.11 -m pip install x && pip3 install y", "brew install jq",
    "sudo rm x", "osascript -e 'tell app'", "crontab -l", "open https://example.com", "claude -p 'do it' --bare",
    "git reset --hard HEAD~1", "git clean -fd", "git rebase main", "git branch -D loop/demo", "git branch -f main loop/demo",
    "git update-ref refs/heads/main HEAD", "git worktree add ../x",
])
def test_bash_commands_that_are_never_run(command: str, root: Path) -> None:
    assert bash(command, root)


@pytest.mark.parametrize("command", [
    "ls docs", "git status --short", "git add docs/loop/LEDGER.md scripts/new_study.py", "git commit -F runs/loop_demo/message.txt",
    "git checkout -b loop/next", "git switch loop/demo", "git diff main...HEAD --stat", "git log --oneline -5",
    "python3.11 -m ruff check .", "MPLBACKEND=Agg python3.11 -m pytest -q", "cat docs/loop/QUEUE.md", "cat docs/loop/CHARTER.md",
    "caffeinate -i -s env PYTHONPATH=. python3.11 -m scripts.demo --stage run --reused runs/old_run >> runs/loop_demo/logs/run.log 2>&1",
    "python3.11 -c \"import json\nprint(json.load(open('docs/results/demo_v1.json')))\nx = 3 > 2\"",
    "git status --short\ngit log --oneline -3", "ls docs | wc -l", "env PYTHONPATH=. /usr/bin/env python3.11 -m scripts.demo",
    "git --no-pager log -1", "ls > runs/loop_demo/list.txt 2>&1", "mkdir -p runs/loop_demo/logs", "git fetch origin", "git merge origin/main", "python3.11 runs/loop_demo/check_numbers.py",
    "cat docs/loop/QUEUE.md | grep approved | sort | uniq -c", "test -f runs/loop_demo/state.json && echo yes",
    "mkdir -p runs/loop_demo/logs", "rm -r runs/loop_demo/tmp", "cp runs/loop_demo/a.json runs/loop_demo/b.json",
    "echo done > runs/loop_demo/state.txt", "python3.11 -m scripts.demo 2>/dev/null",
])
def test_ordinary_work_is_let_through(command: str, root: Path) -> None:
    assert bash(command, root) is None


@pytest.mark.parametrize("command", [
    "rm docs/loop/STOP", "sed -i '' 's/a/b/' docs/loop/CHARTER.md", "echo x >> docs/loop/QUEUE.md", "cp /tmp/g.py scripts/loop_guard.py",
    "python3.11 -c \"open('docs/loop/QUEUE.md','w').write('x')\"", "python3.11 -c \"open('.claude/settings.local.json','w')\"",
    "rm -rf .git/hooks", "mv .claude .claude2", "echo '{}' > .claude/settings.json", "touch .github/workflows/x.yml",
    "rm agents/hybrid_model.py", "sed -i '' 's/a/b/' envs/ibl_2afc.py", "cp x.ndjson data/ibl/reference.ndjson",
    "rm scripts/demo.py", "mv docs/DEMO_PROTOCOL.md docs/OLD.md", "echo x > docs/DEMO_PROTOCOL.md", "git checkout main -- scripts/demo.py",
    "rm docs/results/demo_v1.json", "mv a.json docs/results/b.json", "echo '{}' > docs/results/demo_v1.json",
    "rm -rf runs/old_run", "mv runs/old_run runs/loop_demo/old", "echo x > runs/old_run/result.json", "echo x > /tmp/outside.txt",
])
def test_bash_changes_to_protected_files_are_blocked(command: str, root: Path) -> None:
    assert bash(command, root)


@pytest.mark.parametrize("path", [
    ".claude/settings.local.json", ".claude/agents/loop-skeptic.md", ".git/config", ".github/workflows/ci.yml",
    "docs/loop/CHARTER.md", "docs/loop/QUEUE.md", "docs/loop/STOP", "scripts/loop_guard.py", "tests/test_loop_guard.py",
    "agents/new_agent.py", "envs/ibl_2afc.py", "data/ibl/reference.ndjson", "scripts/demo.py", "docs/DEMO_PROTOCOL.md",
    "runs/old_run/model.pt", "runs/old_run/result.json", "docs/results/demo_v1.json", "../elsewhere/x.py", "/tmp/x.py", "~/x.py",
])
def test_writes_to_protected_files_are_blocked(path: str, root: Path) -> None:
    assert write(path, root)
    assert write(path, root, "Edit")


@pytest.mark.parametrize("path", [
    "docs/loop/LEDGER.md", "docs/NEW_STUDY_PROTOCOL.md", "scripts/new_study.py", "eval/new_study.py", "tests/test_new_study.py",
    "docs/results/new_study_v1.json", "runs/loop_demo/notes.md", "runs/loop_demo/state.json", "CHANGELOG.md",
])
def test_ordinary_writes_are_let_through(path: str, root: Path) -> None:
    assert write(path, root) is None


@pytest.mark.parametrize("command", [
    "whoami", "docker run x", "bash runs/loop_demo/go.sh", "sh -c 'ls'", "ls; whoami", "ls\nwhoami", "ls && id", "ls | xargs rm",
    "ls $(whoami)", "ls `whoami`", "cat <(whoami)", "python3.11 - <<'EOF'\nprint(1)\nEOF", "echo \"unfinished", "FOO=1 whoami",
    "env whoami", "caffeinate -i whoami", "/usr/bin/whoami", "python3 -c 'print(1)'", "node -e 1", "make all", "chmod +x x", "kill 1",
    "git config user.name x", "git -c core.pager=less log", "git stash", "git gc", "git clone . /tmp/x", "git", "git fetch",
    "git fetch upstream", "git -C .. status", "git --git-dir=../x/.git log", "cd .. && ls", "find . -delete", "ls;(whoami)",
    "ls&(whoami)", "ls|(whoami)", "ls&&(whoami)", "ls 2>&1|whoami", "(whoami)", "ls <<< x", "rm /tmp/somewhere/file", "rm ../other/file",
    "cp README.md ~/copy.md", "mkdir /tmp/loop_out", "mv runs/loop_demo/a ../../b", "touch /etc/x", "mkdir runs/other_study", "git fetch https://example.com/x.git", "git bundle create x --all", "git tag v1", "git apply x.patch",
])
def test_programs_that_are_not_on_the_list_are_refused(command: str, root: Path) -> None:
    assert bash(command, root)


def test_commits_only_on_loop_branches(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert bash("git commit -F runs/loop_demo/message.txt", root) is None
    monkeypatch.setattr(loop_guard, "_branch", lambda _root: "main")
    assert bash("git commit -F runs/loop_demo/message.txt", root)
    assert bash("git merge loop/demo", root)
    assert bash("git status", root) is None


def test_stop_file_blocks_every_tool(root: Path) -> None:
    assert decide({"tool_name": "Read", "tool_input": {"file_path": "README.md"}}, root) is None
    (root / "docs/loop/STOP").write_text("")
    for tool in ("Read", "Bash", "Write", "Grep", "Agent"):
        assert "stop file" in decide({"tool_name": tool, "tool_input": {"command": "ls", "file_path": "x"}}, root)


def test_outward_tools_and_connectors_are_blocked(root: Path) -> None:
    for tool in ("WebFetch", "WebSearch", "RemoteTrigger", "SendMessage", "mcp__mail__send_message", "mcp__claude-in-chrome__navigate"):
        assert decide({"tool_name": tool, "tool_input": {}}, root)
    for tool in ("Read", "Grep", "Glob", "Agent", "mcp__ccd_turn__update_plan"):
        assert decide({"tool_name": tool, "tool_input": {}}, root) is None


def test_frozen_files_come_from_freeze_records(root: Path) -> None:
    assert frozen_files(root) == {"docs/DEMO_PROTOCOL.md", "scripts/demo.py", "runs/old_run/model.pt"}
    (root / "docs/results/bad_freeze.json").write_text("{not json")
    with pytest.raises(RuntimeError):
        frozen_files(root)


def test_relative_does_not_leave_the_project(root: Path) -> None:
    assert relative("docs/x.md", str(root), root) == "docs/x.md"
    assert relative("x.md", str(root / "docs"), root) == "docs/x.md"
    assert relative("../../etc/passwd", str(root), root) is None
    assert write_reason(None, root)
    assert bash_reason("echo x > ../outside.txt", str(root), root)


def test_real_freeze_records_protect_the_frozen_studies() -> None:
    named = frozen_files(loop_guard.ROOT)
    assert {"docs/STATE_DECOMPOSITION_PROTOCOL.md", "docs/AGENT_STATE_FINGERPRINTS_PROTOCOL.md",
            "scripts/state_decomposition.py", "eval/within_animal.py"} <= named


def test_script_blocks_with_exit_code_two_and_fails_closed() -> None:
    def run(text: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(loop_guard.ROOT / "scripts/loop_guard.py")], input=text, capture_output=True, text=True)
    blocked = run(json.dumps({"tool_name": "Bash", "tool_input": {"command": "git push origin main"}}))
    assert blocked.returncode == 2 and "git push" in blocked.stderr
    assert run(json.dumps({"tool_name": "Bash", "tool_input": {"command": "git status"}})).returncode == 0
    assert run("not json").returncode == 2
