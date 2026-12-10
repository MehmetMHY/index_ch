"""Tests for the project interpreter launcher."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[1] / "run.py"
    spec = importlib.util.spec_from_file_location("index_ch_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_environment(root, name):
    env = root / name
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python3")
    python.parent.mkdir(parents=True)
    python.write_text("")
    python.chmod(0o755)
    (env / "pyvenv.cfg").write_text("")
    return python


@pytest.mark.parametrize("name", ["env", "venv", ".env", ".venv"])
def test_finds_each_environment(launcher, tmp_path, name):
    python = make_environment(tmp_path, name)
    assert launcher.find_python(str(tmp_path)) == str(python)


def test_prefers_first_environment(launcher, tmp_path):
    make_environment(tmp_path, ".venv")
    make_environment(tmp_path, "venv")
    python = make_environment(tmp_path, "env")
    assert launcher.find_python(str(tmp_path)) == str(python)


def test_skips_incomplete_environment(launcher, tmp_path):
    python = make_environment(tmp_path, "env")
    (python.parent.parent / "pyvenv.cfg").unlink()
    fallback = make_environment(tmp_path, "venv")
    assert launcher.find_python(str(tmp_path)) == str(fallback)


@pytest.mark.skipif(os.name == "nt", reason="Windows does not use Unix execute bits")
def test_skips_non_executable_interpreter(launcher, tmp_path):
    python = make_environment(tmp_path, "env")
    python.chmod(0o644)
    assert launcher.find_python(str(tmp_path)) == sys.executable


def test_falls_back_to_current_interpreter(launcher, tmp_path):
    assert launcher.find_python(str(tmp_path)) == sys.executable


def test_forwards_arguments(launcher, tmp_path, monkeypatch, capsys):
    python = make_environment(tmp_path, ".venv")
    monkeypatch.setattr(launcher, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run.py", "one", "two words"])

    class Executed(Exception):
        pass

    def fake_execv(executable, args):
        assert executable == str(python)
        assert args == [str(python), str(tmp_path / "src/main.py"), "one", "two words"]
        raise Executed

    monkeypatch.setattr(os, "execv", fake_execv)
    with pytest.raises(Executed):
        launcher.main()
    assert capsys.readouterr().out == f"{launcher.BLUE}{python}{launcher.RESET}\n"


def test_reports_launch_failure(launcher, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "ROOT_DIR", str(tmp_path))

    def fail_execv(executable, args):
        raise OSError("bad interpreter")

    monkeypatch.setattr(os, "execv", fail_execv)
    assert launcher.main() == 1
    assert "bad interpreter" in capsys.readouterr().err


@pytest.mark.parametrize("has_environment", [True, False])
def test_launches_from_another_directory(launcher, tmp_path, has_environment):
    root = tmp_path / "project with spaces"
    root.mkdir()
    (root / "run.py").write_text(Path(launcher.__file__).read_text())
    (root / "src").mkdir()
    (root / "src/main.py").write_text(
        "import json, sys\n"
        "print(json.dumps([sys.executable, sys.argv[1:]]))\n"
        "sys.exit(7)\n"
    )
    if has_environment:
        venv.create(root / ".venv", with_pip=False)
        python = (
            root
            / ".venv"
            / ("Scripts/python.exe" if os.name == "nt" else "bin/python3")
        )
    else:
        python = sys.executable
    proc = subprocess.run(
        [sys.executable, str(root / "run.py"), "argument"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 7
    assert proc.stdout.splitlines()[0] == f"{launcher.BLUE}{python}{launcher.RESET}"
    assert json.loads(proc.stdout.splitlines()[1]) == [str(python), ["argument"]]


@pytest.mark.skipif(os.name == "nt", reason="fake fzf uses a Unix shell")
@pytest.mark.parametrize("entrypoint", ["run.py", "src/main.py"])
def test_real_entrypoint_cancels_from_another_directory(launcher, tmp_path, entrypoint):
    root = Path(launcher.__file__).resolve().parent
    home = tmp_path / "home"
    (home / ".ch/tmp").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fzf = bin_dir / "fzf"
    fzf.write_text("#!/bin/sh\nexit 130\n")
    fzf.chmod(0o755)
    environ = os.environ.copy()
    environ.update(HOME=str(home), PATH=str(bin_dir), OPENAI_API_KEY="test-key")

    proc = subprocess.run(
        [sys.executable, str(root / entrypoint)],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    if entrypoint == "run.py":
        python = launcher.find_python(str(root))
        assert proc.stdout == f"{launcher.BLUE}{python}{launcher.RESET}\n"
    else:
        assert proc.stdout == ""
    assert not (home / ".ch/index").exists()
