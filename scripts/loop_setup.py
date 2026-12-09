"""Create and verify the loop checkout: a local copy of the repository that cannot push.

    python -m scripts.loop_setup create <new folder>
    python -m scripts.loop_setup verify [folder]

`create` is run by the owner from the main checkout. `verify` is run by the
loop at the start of every wake-up, in the loop checkout; anything but a clean
result means the loop does nothing. Rules live in `docs/loop/CHARTER.md`.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NO_PUSH = "DISABLED-the-loop-never-pushes"
TEMPLATE = "docs/loop/settings.loop.json"
SETTINGS = ".claude/settings.local.json"
GUARD = "scripts/loop_guard.py"


def _git(folder: Path, *arguments: str) -> str:
    done = subprocess.run(["git", "-C", str(folder), *arguments], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(arguments)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def create(main: Path, folder: Path) -> dict:
    """Clone the main checkout to a new folder, disable pushing, link the run data, install the settings."""
    folder = folder.expanduser().resolve()
    if folder.exists():
        raise RuntimeError(f"{folder} already exists; the loop checkout is made in a new folder")
    if _git(main, "remote", "get-url", "--push", "origin") == NO_PUSH:
        raise RuntimeError("this is a loop checkout; create a new one from the main checkout")
    subprocess.run(["git", "clone", "--quiet", str(main), str(folder)], check=True)
    return install(main, folder)


def install(main: Path, folder: Path) -> dict:
    """Turn a fresh clone into a loop checkout."""
    _git(folder, "remote", "set-url", "--push", "origin", NO_PUSH)
    if (main / "runs").is_dir():
        (folder / "runs").symlink_to(main / "runs", target_is_directory=True)
        with open(folder / ".git/info/exclude", "a") as exclude:  # `runs/` in .gitignore does not cover a link
            exclude.write("/runs\n")
    settings = (folder / TEMPLATE).read_text().replace("{CHECKOUT}", str(folder))
    (folder / ".claude").mkdir(exist_ok=True)
    (folder / SETTINGS).write_text(settings)
    return verify(folder)


def _guard(folder: Path, command: str) -> int:
    event = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(folder)})
    return subprocess.run([sys.executable, str(folder / GUARD)], input=event, capture_output=True, text=True).returncode


def verify(folder: Path) -> dict:
    """Each condition the loop checkout must meet, and whether all of them hold."""
    folder, checks = folder.resolve(), {}
    try:
        remotes = _git(folder, "remote").split()
        checks["one remote, named origin"] = remotes == ["origin"]
        checks["push address is disabled"] = _git(folder, "remote", "get-url", "--push", "origin") == NO_PUSH
        fetch = _git(folder, "remote", "get-url", "origin")
        checks["fetch address is a local folder"] = fetch.startswith("/") and Path(fetch).is_dir()
    except RuntimeError:
        checks["git remotes can be read"] = False
    try:
        settings = json.loads((folder / SETTINGS).read_text())
        hooks = [hook for entry in settings["hooks"]["PreToolUse"] if not entry.get("matcher") for hook in entry["hooks"]]
        checks["guard hook covers every tool and fails closed"] = any(
            str(folder / GUARD) in hook.get("command", "") and hook.get("onFailure") == "block" for hook in hooks)
        mode = settings["permissions"].get("defaultMode")
        checks["settings ask for the allowed-commands mode"] = mode == "dontAsk"
        checks["push is on the deny list"] = any("git push" in rule for rule in settings["permissions"].get("deny", []))
    except (OSError, ValueError, KeyError, TypeError):
        checks["settings file is present and well formed"] = False
    if (folder / GUARD).exists():
        checks["guard blocks a push"] = _guard(folder, "git push origin main") == 2
        checks["guard refuses a program that is not on its list"] = _guard(folder, "whoami") == 2
        checks["guard lets ordinary work through"] = _guard(folder, "git status --short") == 0 or (folder / "docs/loop/STOP").exists()
    else:
        checks["guard is present"] = False
    checks["run data is reachable"] = (folder / "runs").is_dir()
    return {"folder": str(folder), "checks": checks, "stop_file_present": (folder / "docs/loop/STOP").exists(),
            "ready": all(checks.values())}


def main(argv: list[str]) -> int:
    try:
        if len(argv) == 2 and argv[0] == "create":
            result = create(ROOT, Path(argv[1]))
        elif argv and argv[0] == "verify" and len(argv) <= 2:
            result = verify(Path(argv[1]) if len(argv) == 2 else ROOT)
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except (RuntimeError, subprocess.CalledProcessError, OSError) as error:
        print(f"Failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=1))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
