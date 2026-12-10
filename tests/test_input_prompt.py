"""Colored input must not count ANSI escapes toward the prompt width."""

import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import pytest

from input_prompt import read_input


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("> ", "> "),
        (
            "\033[1m\033[34m> \033[0m",
            "\001\033[1m\002\001\033[34m\002> \001\033[0m\002",
        ),
        (
            "\033[96m[1w]\033[0m\033[94m> \033[0m",
            "\001\033[96m\002[1w]\001\033[0m\002" "\001\033[94m\002> \001\033[0m\002",
        ),
    ],
)
def test_interactive_prompt_marks_only_colors(monkeypatch, prompt, expected):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    with patch.dict(sys.modules, {"readline": object()}), patch(
        "builtins.input", return_value="long query"
    ) as read:
        assert read_input(prompt) == "long query"
    read.assert_called_once_with(expected)


@pytest.mark.parametrize(
    "stdin_tty, stdout_tty", [(False, False), (True, False), (False, True)]
)
def test_noninteractive_input_has_no_readline_markers(
    monkeypatch, stdin_tty, stdout_tty
):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: stdin_tty)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout_tty)
    prompt = "\033[34m> \033[0m"
    with patch("builtins.input", return_value="query") as read:
        assert read_input(prompt) == "query"
    read.assert_called_once_with(prompt)


def test_missing_readline_leaves_prompt_unchanged(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    prompt = "\033[34m> \033[0m"
    with patch.dict(sys.modules, {"readline": None}), patch(
        "builtins.input", return_value="query"
    ) as read:
        assert read_input(prompt) == "query"
    read.assert_called_once_with(prompt)


@pytest.mark.parametrize("exc", [EOFError, KeyboardInterrupt])
def test_interrupts_propagate(exc):
    with patch("builtins.input", side_effect=exc), pytest.raises(exc):
        read_input("> ")


@pytest.mark.skipif(os.name == "nt", reason="requires a Unix pseudo-terminal")
@pytest.mark.parametrize(
    "prompt, visible_width",
    [
        ("\033[1m\033[34m> \033[0m", 2),
        ("\033[96m[1w]\033[0m\033[94m> \033[0m", 6),
    ],
)
def test_wrapped_input_cursor_and_editing_in_real_terminal(
    tmp_path, prompt, visible_width
):
    """Ctrl-A must return to the prompt row, not overwrite the output above it."""
    readline = pytest.importorskip("readline")
    if "GNU" not in (readline.__doc__ or ""):
        pytest.skip("cursor escape assertions target GNU Readline")
    import errno
    import pty
    import select
    import signal
    import time

    src = Path(__file__).resolve().parents[1] / "src"
    code = f"""
import fcntl, json, readline, struct, sys, termios
sys.path.insert(0, {str(src)!r})
from input_prompt import read_input
fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack('HHHH', 24, 40, 0, 0))
readline.parse_and_bind('set editing-mode emacs')
readline.parse_and_bind('set horizontal-scroll-mode off')
readline.parse_and_bind('set enable-bracketed-paste off')
print('OUTPUT ABOVE PROMPT', flush=True)
text = read_input({prompt!r})
print('RESULT:' + json.dumps(text), flush=True)
"""
    pid, fd = pty.fork()
    if pid == 0:
        os.environ.update(TERM="xterm", INPUTRC=os.devnull, HOME=str(tmp_path))
        os.execv(sys.executable, [sys.executable, "-u", "-c", code])

    def receive(until=None):
        out = b""
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not select.select([fd], [], [], 0.1)[0]:
                if until is None and out:
                    return out
                continue
            try:
                chunk = os.read(fd, 8192)
            except OSError as exc:
                if exc.errno == errno.EIO:
                    break
                raise
            if not chunk:
                break
            out += chunk
            if until is not None and until in out:
                return out
        if until is not None:
            assert until in out, repr(out)
        assert out, "No terminal output"
        return out

    try:
        initial = receive(until=b"> ")
        assert b"\001" not in initial and b"\002" not in initial
        # More than two screen rows, but not exactly on a wrap boundary.
        text = b"abcdefghijklmnopqrstuvwxyZ0123456789" * 3
        os.write(fd, text)
        echoed = receive()
        assert b"\001" not in echoed and b"\002" not in echoed
        os.write(fd, b"\x01")  # Ctrl-A: start of input, across wrapped rows
        movement = receive()
        moved_up = sum(int(n or 1) for n in re.findall(rb"\x1b\[(\d*)A", movement))
        assert moved_up == (visible_width + len(text)) // 40, repr(movement)
        os.write(fd, b"START ")
        receive()
        os.write(fd, b"\x05")  # Ctrl-E: end of input
        receive()
        os.write(fd, b" END\x7f!")  # Backspace and insert at the wrapped tail
        receive()
        os.write(fd, b"\r")
        result = receive(until=b"RESULT:")
        payload = result.split(b"RESULT:", 1)[1]
        if b"\n" not in payload:
            payload += receive(until=b"\n")
        assert json.loads(payload.splitlines()[0]) == "START " + text.decode() + " EN!"
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        os.close(fd)
