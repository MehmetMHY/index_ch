#!/usr/bin/env python3
"""Launch src/main.py with a project virtual environment when available."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_DIRS = ("env", "venv", ".env", ".venv")
BLUE = "\033[34m"
RESET = "\033[0m"


def find_python(root):
    """Prefer a usable project virtual environment over the current Python."""
    for name in ENV_DIRS:
        env = os.path.join(root, name)
        if os.name == "nt":
            python = os.path.join(env, "Scripts", "python.exe")
        else:
            python = os.path.join(env, "bin", "python3")
        if (
            os.path.isfile(os.path.join(env, "pyvenv.cfg"))
            and os.path.isfile(python)
            and os.access(python, os.X_OK)
        ):
            return python
    return sys.executable


def main():
    python = find_python(ROOT_DIR)
    script = os.path.join(ROOT_DIR, "src", "main.py")
    print(f"{BLUE}{python}{RESET}", flush=True)
    try:
        os.execv(python, [python, script, *sys.argv[1:]])
    except OSError as exc:
        print(f"Could not launch {python}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
