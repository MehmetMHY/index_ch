"""Read colored prompts without confusing the terminal line editor."""

import re
import sys

_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def read_input(prompt):
    """Mark colors as zero-width for Readline; keep plain input unchanged."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            import readline  # noqa: F401 (enables line editing)
        except ImportError:
            pass
        else:
            prompt = _ANSI_RE.sub(lambda m: "\001" + m.group() + "\002", prompt)
    return input(prompt)
