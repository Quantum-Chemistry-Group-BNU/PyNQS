"""Offline, applicable patches describing the source tree used at startup."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import subprocess


def git_worktree_snapshot(repo_root: Path | None = None) -> str:
    """Compare working files with HEAD without changing the index.

    Enabled by default; set PYNQS_GIT_SNAPSHOT=false or 0 to disable.
    """
    if os.getenv("PYNQS_GIT_SNAPSHOT", "true").strip().lower() not in ("true", "1"):
        return ""

    directory = Path(__file__).resolve().parents[2] if repo_root is None else Path(repo_root)

    def git(*args: str, allowed: tuple[int, ...] = (0,)) -> bytes:
        result = subprocess.run(
            ["git", "--no-pager", "-c", "color.ui=false", *args],
            cwd=directory,
            # Older Git accepts the environment setting without a newer CLI option.
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            capture_output=True,
            timeout=30,
        )
        if result.returncode not in allowed:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
        return result.stdout

    try:
        directory = Path(os.fsdecode(git("rev-parse", "--show-toplevel")).rstrip("\n"))
        revision = git("rev-parse", "HEAD").decode().strip()
        tracked = git("diff", "--name-only", "--no-renames", "-z", "HEAD", "--")
        untracked = git("ls-files", "--others", "--exclude-standard", "-z")
        names = [path for path in tracked.split(b"\0") if path]
        new_names = [path for path in untracked.split(b"\0") if path]
        lines = [
            "Git source snapshot (offline; working tree compared with local HEAD)",
            f"Repository: {directory}",
            f"Base commit: {revision}",
            f"Changed files: {len(names) + len(new_names)}",
        ]
        lines.extend(f"Changed file: {name.decode('utf-8', errors='backslashreplace')!r}" for name in names)
        lines.extend(
            f"Untracked file: {name.decode('utf-8', errors='backslashreplace')!r}" for name in new_names
        )
        if not names and not new_names:
            return "\n".join(lines + ["Working tree matches HEAD; no non-ignored untracked files."])
        options = ("--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames")
        patches = [git("diff", *options, "HEAD", "--")]
        for name in new_names:
            patches.append(
                git("diff", "--no-index", *options, "--", "/dev/null", os.fsdecode(name), allowed=(0, 1))
            )
        patch = b"".join(patches)
        try:
            text = patch.decode("utf-8")
            encoding = "utf-8"
        except UnicodeDecodeError:
            text = base64.b64encode(patch).decode("ascii") + "\n"
            encoding = "base64 (decode before git apply)"
        lines.extend(
            (
                f"Patch encoding: {encoding}",
                "===== BEGIN GIT PATCH =====",
                text,
                "===== END GIT PATCH =====",
            )
        )
        return "\n".join(lines)
    except (OSError, RuntimeError, UnicodeError, subprocess.TimeoutExpired) as exc:
        return f"Git source snapshot unavailable: {exc}"
