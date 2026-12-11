#!/usr/bin/env python3
"""Fail when a tracked file names something that must not be in a public repository.

Searches every tracked text file for a home-directory path, a private storage URI, a link
to an experiment tracker, a personal GitHub namespace, and a repository name ending in
``-private``. There is no allow-list.

Typical usage::

    python scripts/lint_public_names.py
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

# Written in pieces so this file does not match itself.
PATTERNS = {
    "home-directory path": re.compile(r"/(?:home|Users)" + r"/[A-Za-z_][\w.-]*/"),
    "private storage URI": re.compile(r"\br2" + r"://"),
    "experiment tracker link": re.compile(r"wandb" + r"\.ai/"),
    "personal GitHub namespace": re.compile(r"\bktinubu" + r"/"),
    "private repository name": re.compile(r"[\w.]-private" + r"(?![\w-])"),
}


def findings(path: Path) -> list[str]:
    """Return one message per offending line of a file.

    :param path: Tracked file.
    :returns: ``path:line: what`` messages; empty for a binary or clean file.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, FileNotFoundError):
        return []
    return [
        f"{path}:{number}: {what}"
        for number, line in enumerate(lines, start=1)
        for what, pattern in PATTERNS.items()
        if pattern.search(line)
    ]


def main() -> int:
    """Check every tracked file.

    :returns: Process exit status: 1 when anything was found.
    """
    tracked = subprocess.run(  # noqa: S603 — fixed arguments, no shell
        [shutil.which("git") or "git", "ls-files", "-z"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    found = [message for name in tracked if name for message in findings(Path(name))]
    sys.stdout.write("".join(f"{message}\n" for message in found))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
