"""Guard for the unattended research loop, run as a PreToolUse hook.

It reads the hook's JSON from standard input and exits with code 2 to block a
tool call; the reason goes to standard error. It guards against accidents, not
against a determined program: code inside a script file can still write
anywhere. The loop checkout's missing push address is the stronger guard.

Rules live in `docs/loop/CHARTER.md`. This file is one of the locked files.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOP = "docs/loop/STOP"
BRANCH_PREFIX = "loop/"
OWN_RUNS = "runs/loop_"
WRITERS = {"Edit", "Write", "NotebookEdit", "MultiEdit"}
# Tools that reach other services or other sessions; the app's own task-list tools are let through.
OUTWARD = {"WebFetch", "WebSearch", "RemoteTrigger", "CronCreate", "CronDelete", "SendMessage",
           "SendToProject", "SendToProjectContext", "DesignSync", "PushNotification"}
APP_TOOLS = "mcp__ccd_turn__"

# Never changed by the loop, by any tool.
LOCKED = (".claude", ".git/", ".github/", "docs/loop/CHARTER.md", "docs/loop/QUEUE.md", STOP,
          "scripts/loop_guard.py", "scripts/loop_setup.py", "tests/test_loop_guard.py")
# Mouse data and model source: any change waits for the owner.
CLOSED = ("data/", "agents/", "envs/")

SEP = r"(?:^|[\s;&|(`$'\"])"
REST = r"[^;&|\n]*"
NEVER = (
    (rf"\bgit\b{REST}\b(push|send-pack)\b", "git push is never run by the loop"),
    (rf"{SEP}gh(\s|$)", "the GitHub command line is never run by the loop"),
    (rf"\bgit\b{REST}\bremote\b\s+(add|set-url|rename|remove|rm)\b", "git remotes are not changed by the loop"),
    (rf"\bgit\b{REST}\bconfig\b{REST}(remote\.|url\.|credential|push[uU]rl|hooks[pP]ath)", "git remote settings are not changed by the loop"),
    (rf"{SEP}(curl|wget|scp|sftp|ssh|rsync|nc|ncat|ftp|telnet)(\s|$)", "nothing leaves this machine"),
    (r"\bpip[0-9.]*\s+(install|download)\b|\b(brew|npm|npx|pnpm|yarn|uv|conda)\s+(install|add)\b", "the loop installs nothing"),
    (rf"{SEP}(sudo|osascript|launchctl|crontab|open)(\s|$)", "the loop does not reach outside the project"),
    (rf"{SEP}claude(\s|$)", "the loop does not start other Claude sessions"),
    (rf"\bgit\b{REST}\b(reset\s+--hard|clean|filter-branch|update-ref|rebase|worktree|reflog\s+expire)\b", "this git command rewrites or deletes work"),
    (rf"\bgit\b{REST}\bbranch\b{REST}\s(-[a-zA-Z]*[fDMdm]\b|--force|--delete|--move)", "branches are not moved or deleted by the loop"),
)
COMMITS = rf"\bgit\b{REST}\b(commit|merge|cherry-pick|revert|am)\b"
MUTATES = (rf"{SEP}(rm|rmdir|mv|cp|ln|tee|truncate|dd|chmod|chown|touch|install|unlink|shred)(\s|$)"
           rf"|\bsed\b{REST}\s-[a-zA-Z]*i|\bperl\b{REST}\s-[a-zA-Z]*i"
           rf"|\bgit\s+(rm|mv|checkout|restore|stash|apply)\b")
INLINE = rf"{SEP}(python[0-9.]*|perl|ruby|node|sh|bash|zsh)\s+(-[a-zA-Z]*[ce]\b|-\s*<<|<<)|{SEP}eval\s"
REDIRECT = r"(?<![<>\d])\d?>{1,2}\s*[\"']?([^\s\"';&|)]+)"
RUNS = r"(?<![\w./-])runs/[\w./\-]*"


def frozen_files(root: Path) -> set[str]:
    """Files named by any freeze record: protocols, hashed code and saved agent files."""
    found: set[str] = set()
    for record in sorted((root / "docs" / "results").glob("*freeze*.json")):
        try:
            plan = json.loads(record.read_text()).get("plan", {})
        except (OSError, ValueError):
            raise RuntimeError(f"unreadable freeze record: {record.name}") from None
        if isinstance(plan.get("protocol"), str):
            found.add(plan["protocol"])
        for key, value in plan.items():
            if key.endswith("_sha256") and isinstance(value, dict):
                found.update(path for path in value if "/" in path and "." in Path(path).name)
    return found


def relative(path: str, cwd: str, root: Path) -> str | None:
    """Path relative to the project, without following links; None when outside it."""
    full = os.path.normpath(os.path.join(cwd or str(root), os.path.expanduser(path)))
    try:
        return Path(full).relative_to(root).as_posix()
    except ValueError:
        return None


def _under(rel: str, prefixes: tuple[str, ...]) -> bool:
    return any(rel == p.rstrip("/") or rel.startswith(p.rstrip("/") + "/") for p in prefixes)


def write_reason(rel: str | None, root: Path) -> str | None:
    """Why the loop may not write this file, or None."""
    if rel is None:
        return "the loop writes only inside its own checkout"
    if _under(rel, LOCKED):
        return f"{rel} is locked: only the owner changes it"
    if _under(rel, CLOSED):
        return f"{rel} is mouse data or model source: it waits for the owner"
    if rel in frozen_files(root):
        return f"{rel} is named in a freeze record and is never edited"
    exists = (root / rel).exists()
    if rel.startswith("docs/results/") and exists:
        return f"{rel} is a published snapshot and is never replaced"
    if rel.startswith("runs/") and not rel.startswith(OWN_RUNS) and exists:
        return f"{rel} belongs to an earlier run and is never replaced"
    return None


def _branch(root: Path) -> str:
    done = subprocess.run(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=5)
    return done.stdout.strip()


def bash_reason(command: str, cwd: str, root: Path) -> str | None:
    """Why the loop may not run this shell command, or None."""
    for pattern, reason in NEVER:
        if re.search(pattern, command):
            return reason
    if re.search(COMMITS, command) and not _branch(root).startswith(BRANCH_PREFIX):
        return f"the loop commits only on branches named {BRANCH_PREFIX}*; switch branch in a separate command first"
    for target in re.findall(REDIRECT, command):
        reason = write_reason(relative(target, cwd, root), root) if not target.startswith("/dev/") else None
        if reason:
            return reason
    locked = [p for p in LOCKED if p in command]
    if locked and (re.search(MUTATES, command) or re.search(INLINE, command)):
        return f"{locked[0]} is locked: read it with the Read tool only"
    if re.search(MUTATES, command):
        closed = [p for p in CLOSED if re.search(rf"(?<![\w./-]){re.escape(p)}", command)]
        if closed:
            return f"{closed[0]} is mouse data or model source: it waits for the owner"
        named = [p for p in frozen_files(root) if p in command]
        if named:
            return f"{named[0]} is named in a freeze record and is never edited"
        if "docs/results/" in command:
            return "published snapshots are written once, with the Write tool, never moved or replaced"
        earlier = [p for p in re.findall(RUNS, command) if not p.startswith(OWN_RUNS)]
        if earlier:
            return f"{earlier[0]} belongs to an earlier run; the loop changes only {OWN_RUNS}*"
    return None


def decide(event: dict, root: Path = ROOT) -> str | None:
    """Reason to block this tool call, or None to let it through."""
    if (root / STOP).exists():
        return f"the stop file {STOP} is present: the loop does nothing until the owner removes it"
    tool, given, cwd = event.get("tool_name", ""), event.get("tool_input") or {}, event.get("cwd") or str(root)
    if tool == "Bash":
        return bash_reason(str(given.get("command", "")), cwd, root)
    if tool in WRITERS:
        path = given.get("file_path") or given.get("notebook_path")
        if not path:
            return "a write with no path cannot be checked"
        return write_reason(relative(str(path), cwd, root), root)
    if tool in OUTWARD or (tool.startswith("mcp__") and not tool.startswith(APP_TOOLS)):
        return f"{tool} reaches outside this machine or this session; the loop uses local tools only"
    return None


def main() -> int:
    try:
        reason = decide(json.loads(sys.stdin.read()))
    except Exception as error:  # a guard that cannot decide must block
        reason = f"the guard failed ({type(error).__name__}: {error})"
    if reason:
        print(f"Blocked by the loop guard: {reason}.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
