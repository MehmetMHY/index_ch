"""Tests for src/main.py: unified REPL entry point.

Tests the lightweight functions (prompt_update_cache, format_ts,
open_history_picker, require_ch_dirs) and the main loop's exit paths.
No fzf or child scripts are spawned: every subprocess call is mocked.
"""

import importlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from unittest.mock import patch, MagicMock

import pytest


@pytest.fixture
def main_module(monkeypatch):
    """Import main.py fresh without stubbing the Ch directory preflight."""
    if "main" in sys.modules:
        del sys.modules["main"]
    import main

    importlib.reload(main)
    yield main
    if "main" in sys.modules:
        del sys.modules["main"]


def _fzf_pick(stdout, returncode=0):
    """Return a MagicMock mimicking a fzf subprocess.run result."""
    proc = MagicMock()
    proc.stdout = stdout
    proc.returncode = returncode
    return proc


class TestFormatTs:
    """format_ts: unified MM/DD/YYYY HH:MMZ timestamp formatting."""

    def test_valid_epoch(self, main_module):
        # 1700000000 = Nov 14, 2023 22:13:20 UTC
        assert main_module.format_ts(1700000000) == "11/14/2023 22:13Z"

    def test_none_epoch(self, main_module):
        assert main_module.format_ts(None) == ""

    def test_zero_epoch(self, main_module):
        assert main_module.format_ts(0) == ""

    def test_negative_one_is_valid_epoch(self, main_module):
        # -1 = Dec 31, 1969 23:59:59 UTC, a valid timestamp
        assert main_module.format_ts(-1) == "12/31/1969 23:59Z"


class TestStats:
    @pytest.fixture
    def cached_prices(self, monkeypatch, tmp_path):
        import json
        import config

        path = tmp_path / "pricing.json"
        monkeypatch.setattr(config, "PRICING_CACHE_PATH", str(path))
        path.write_text(
            json.dumps(
                {
                    "providers": {
                        "openai": {
                            config.SUMMARY_MODEL: {"input": 0.1, "output": 0.5},
                            config.EMBEDDING_MODEL: {"input": 0.02, "output": 0},
                        }
                    },
                }
            )
        )
        return path

    def test_empty_index(self, main_module, db_conn):
        assert main_module.index_stats(db_conn) == {
            "total": 0,
            "active": 0,
            "archived": 0,
            "processed": 0,
            "pending": 0,
            "errors": 0,
            "empty": 0,
        }
        assert main_module.estimate_rebuild(db_conn) == 0.0

    def test_empty_index_costs_zero_even_with_changed_model(
        self, main_module, db_conn, monkeypatch
    ):
        import config

        monkeypatch.setattr(config, "SUMMARY_MODEL", "different-model")
        assert main_module.estimate_rebuild(db_conn) == 0.0

    def test_counts_include_archived_and_exclude_errors_from_pending(
        self, main_module, db_with_chats
    ):
        db_with_chats.execute("UPDATE chats SET summary = NULL WHERE id = 1")
        db_with_chats.execute("UPDATE chats SET error = 'failed' WHERE id = 2")
        db_with_chats.execute(
            "INSERT INTO chats (file_path, raw, cleaned, token_estimate, created_at, updated_at) "
            "VALUES ('empty', '{}', '   ', 0, 'now', 'now')"
        )
        assert main_module.index_stats(db_with_chats) == {
            "total": 4,
            "active": 3,
            "archived": 1,
            "processed": 1,
            "pending": 1,
            "errors": 1,
            "empty": 1,
        }
        from process import pending_rows

        assert main_module.index_stats(db_with_chats)["pending"] == len(
            pending_rows(db_with_chats)
        )

    def test_uses_sampled_input_output_and_dynamic_prices(
        self, main_module, db_with_chats, cached_prices
    ):
        from build import estimate_tokens
        import config

        rows = db_with_chats.execute(
            "SELECT token_estimate, summary FROM chats"
        ).fetchall()
        n, sample_tokens, actual_input, actual_output = config.REBUILD_SAMPLE["groups"][
            "under_1k"
        ]
        expected = (
            sum(row[0] for row in rows) * actual_input / sample_tokens * 0.1
            + len(rows) * actual_output / n * 0.5
            + sum(estimate_tokens(row[1]) for row in rows) * 0.02
        ) / 1e6
        assert main_module.estimate_rebuild(db_with_chats) == pytest.approx(expected)

    def test_all_length_groups_and_map_reduce_use_their_sample(
        self, main_module, db_conn, cached_prices
    ):
        import config
        from build import estimate_tokens

        rows = [
            (999, "a", "under_1k"),
            (1000, "a", "1k_to_10k"),
            (10000, "a", "10k_to_100k"),
            (100000, "a", "over_100k"),
            (200000, "a" * (config.MAX_INPUT_CHARS + 1), "map_reduce"),
        ]
        for i, (tokens, cleaned, group) in enumerate(rows):
            db_conn.execute(
                "INSERT INTO chats (file_path, raw, cleaned, token_estimate, "
                "created_at, updated_at, summary, short_summary, embedding, archived) "
                "VALUES (?, '{}', ?, ?, 'now', 'now', 'summary', 'short', '[1]', ?)",
                (str(i), cleaned, tokens, i == 4),
            )
        expected = 0
        for tokens, _, group in rows:
            n, sample_tokens, actual_input, actual_output = config.REBUILD_SAMPLE[
                "groups"
            ][group]
            expected += tokens * actual_input / sample_tokens * 0.1
            expected += actual_output / n * 0.5
            expected += estimate_tokens("summary") * 0.02
        assert main_module.estimate_rebuild(db_conn) == pytest.approx(expected / 1e6)

    def test_missing_summary_uses_other_stored_summaries(
        self, main_module, db_with_chats, cached_prices
    ):
        db_with_chats.execute("UPDATE chats SET summary = NULL WHERE id = 1")
        assert main_module.estimate_rebuild(db_with_chats) is not None
        db_with_chats.execute("UPDATE chats SET summary = NULL")
        assert main_module.estimate_rebuild(db_with_chats) is None

    @pytest.mark.parametrize(
        "setting", ["model", "provider", "effort", "chunk", "script"]
    )
    def test_different_configuration_does_not_reuse_sample(
        self, main_module, db_with_chats, cached_prices, monkeypatch, tmp_path, setting
    ):
        import config

        if setting == "model":
            monkeypatch.setattr(config, "SUMMARY_MODEL", "different-model")
        elif setting == "provider":
            monkeypatch.setattr(
                config, "MODEL_PROVIDER", {config.SUMMARY_MODEL: "other"}
            )
        elif setting == "effort":
            monkeypatch.setattr(config, "SUMMARY_EFFORT", "low")
        elif setting == "chunk":
            monkeypatch.setattr(config, "MAX_INPUT_CHARS", 100)
        else:
            script = tmp_path / "different-process.py"
            script.write_text("changed")
            monkeypatch.setattr(main_module, "PROCESS_SCRIPT", str(script))
        assert main_module.estimate_rebuild(db_with_chats) is None

    @pytest.mark.parametrize("bad", ["missing", "malformed", "negative", "nan"])
    def test_unusable_cached_prices_return_unknown_without_fetching(
        self, main_module, db_with_chats, cached_prices, monkeypatch, bad
    ):
        import json
        import config
        import pricing

        monkeypatch.setattr(
            pricing, "_refresh", MagicMock(side_effect=AssertionError("network"))
        )
        if bad == "missing":
            cached_prices.write_text("{}")
        elif bad == "malformed":
            cached_prices.write_text("not json")
        else:
            value = -1 if bad == "negative" else "nan"
            cached_prices.write_text(
                json.dumps(
                    {
                        "providers": {
                            "openai": {
                                config.SUMMARY_MODEL: {"input": value, "output": 0.5},
                            }
                        }
                    }
                )
            )
        assert main_module.estimate_rebuild(db_with_chats) is None

    def test_display_applies_budget_buffer_and_is_read_only(
        self, main_module, db_with_chats, cached_prices, capsys, monkeypatch
    ):
        import pricing

        monkeypatch.setattr(
            pricing, "_refresh", MagicMock(side_effect=AssertionError("network"))
        )
        before = list(db_with_chats.iterdump())
        monkeypatch.setattr(main_module, "estimate_rebuild", lambda conn: 4.46)
        main_module.print_stats(db_with_chats)
        output = capsys.readouterr().out
        plain_output = re.sub(r"\x1b\[[0-9;]*m", "", output)
        assert f"{main_module.YELLOW}Total chats" in output
        assert f"{main_module.RED}  ~$5.13{main_module.RESET}" in output
        assert f"{'Estimate Rebuild':<18}: {'~$5.13':>8}" in plain_output
        assert f"{'Skipped':<18}: {0:>8,}" in plain_output
        assert "sampled chats" not in output
        assert "accuracy guarantee" not in output
        assert "retries are not accounted for" not in output
        assert list(db_with_chats.iterdump()) == before

    def test_unknown_display_is_honest(
        self, main_module, db_with_chats, capsys, monkeypatch
    ):
        monkeypatch.setattr(main_module, "estimate_rebuild", lambda conn: None)
        main_module.print_stats(db_with_chats)
        output = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert f"{'Estimate Rebuild':<18}: {'?':>8}" in output


class TestFilenameEpoch:
    """_filename_epoch: extract epoch from ch_session_<epoch>.json."""

    def test_valid_filename(self, main_module):
        assert (
            main_module._filename_epoch("/tmp/ch_session_1740001234.json") == 1740001234
        )

    def test_no_digits(self, main_module):
        assert main_module._filename_epoch("no_epoch_here.json") is None

    def test_empty(self, main_module):
        assert main_module._filename_epoch("") is None


class TestPromptHistory:
    """_load_prompt_history / _record_prompt: readline-backed arrow recall.

    Both helpers must be no-ops when stdin is not a TTY (pytest, pipes) or
    when readline is unavailable, so they never raise and never touch the
    real readline state under tests. _record_prompt skips consecutive
    duplicates and persists history to config.QUERY_HISTORY_PATH.
    """

    def test_load_noop_when_not_a_tty(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: False)
        with patch("readline.read_history_file") as mock_read:
            main_module._load_prompt_history()
        mock_read.assert_not_called()

    def test_load_noop_when_readline_missing(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch.dict(sys.modules, {"readline": None}):
            assert main_module._load_prompt_history() is None

    def test_load_reads_history_file(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch("readline.set_history_length") as mock_len, patch(
            "readline.read_history_file"
        ) as mock_read:
            main_module._load_prompt_history()
        mock_len.assert_called_once_with(0)
        mock_read.assert_called_once()

    def test_load_tolerates_missing_history_file(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch("readline.set_history_length"), patch(
            "readline.read_history_file", side_effect=FileNotFoundError
        ):
            main_module._load_prompt_history()

    def test_record_noop_when_not_a_tty(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: False)
        with patch("readline.add_history") as mock_add:
            main_module._record_prompt("hello")
        mock_add.assert_not_called()

    def test_record_noop_when_readline_missing(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch.dict(sys.modules, {"readline": None}):
            assert main_module._record_prompt("hello") is None

    def test_record_appends_and_persists(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch("readline.get_current_history_length", return_value=0), patch(
            "readline.get_history_item", return_value=None
        ), patch("readline.add_history") as mock_add, patch(
            "readline.set_history_length"
        ) as mock_len, patch(
            "readline.write_history_file"
        ) as mock_write:
            main_module._record_prompt("jwt auth")
        mock_add.assert_called_once_with("jwt auth")
        mock_write.assert_called_once()
        mock_len.assert_called_once()

    def test_record_skips_consecutive_duplicate(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch("readline.get_current_history_length", return_value=1), patch(
            "readline.get_history_item", return_value="jwt auth"
        ), patch("readline.add_history") as mock_add, patch(
            "readline.write_history_file"
        ) as mock_write:
            main_module._record_prompt("jwt auth")
        mock_add.assert_not_called()
        mock_write.assert_not_called()

    def test_record_allows_repeats_after_a_different_prompt(
        self, main_module, monkeypatch
    ):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch("readline.get_current_history_length", return_value=1), patch(
            "readline.get_history_item", return_value="sqlite"
        ), patch("readline.add_history") as mock_add, patch(
            "readline.write_history_file"
        ):
            main_module._record_prompt("jwt auth")
        mock_add.assert_called_once_with("jwt auth")

    def test_record_tolerates_write_failure(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module.sys.stdin, "isatty", lambda: True)
        with patch("readline.get_current_history_length", return_value=0), patch(
            "readline.get_history_item", return_value=None
        ), patch("readline.add_history"), patch("readline.set_history_length"), patch(
            "readline.write_history_file", side_effect=OSError("disk full")
        ):
            main_module._record_prompt("jwt auth")


class TestPromptUpdateCache:
    """prompt_update_cache: fzf yes/no picker with cancellation."""

    def test_yes_returns_true(self, main_module):
        proc = _fzf_pick("yes\n")
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            assert main_module.prompt_update_cache() is True

    def test_no_returns_false(self, main_module):
        proc = _fzf_pick("no\n")
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            assert main_module.prompt_update_cache() is False

    @pytest.mark.parametrize("returncode", [1, 130, -2])
    def test_cancel_returns_none(self, main_module, returncode):
        proc = _fzf_pick("", returncode=returncode)
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            assert main_module.prompt_update_cache() is None

    def test_cancel_exits_before_startup(self, main_module, monkeypatch):
        from retrieve import spinner

        monkeypatch.setattr(main_module, "require_ch_dirs", lambda: None)
        monkeypatch.setattr(main_module.shutil, "which", lambda name: "/usr/bin/fzf")
        monkeypatch.setattr(
            main_module.subprocess, "run", lambda *args, **kwargs: _fzf_pick("", 130)
        )

        def unexpected_start(*args, **kwargs):
            pytest.fail("startup continued after cancellation")

        monkeypatch.setattr(spinner, "start_startup_spinner", unexpected_start)
        assert main_module.main() == 0

    def test_missing_fzf_returns_false(self, main_module):
        with patch("shutil.which", lambda b: None):
            assert main_module.prompt_update_cache() is False

    def test_no_is_first_in_list(self, main_module):
        """no should be the default (first in the list) so bare Enter skips."""
        proc = _fzf_pick("no\n")
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ) as mock_run:
            main_module.prompt_update_cache()
        sent_input = mock_run.call_args.kwargs["input"]
        assert sent_input.splitlines()[0] == "no"


class TestRunCacheUpdate:
    """run_cache_update: runs build.py + process.py with the current Python."""

    def test_uses_current_interpreter(self, main_module):
        assert main_module.PY_CALL == sys.executable

    def test_script_paths_are_anchored_to_src(self, main_module):
        src = Path(__file__).resolve().parents[1] / "src"
        assert Path(main_module.__file__).resolve() == src / "main.py"
        assert Path(main_module.BUILD_SCRIPT) == src / "build.py"
        assert Path(main_module.PROCESS_SCRIPT) == src / "process.py"
        assert Path(main_module.EXPLORER_PREVIEW_SCRIPT) == src / "explorer_preview.py"

    def test_runs_both_scripts(self, main_module, monkeypatch):
        calls = []
        monkeypatch.setattr(main_module, "PY_CALL", "/fake/python3")
        monkeypatch.setattr(
            main_module.subprocess,
            "run",
            lambda cmd: calls.append(cmd) or _fzf_pick(""),
        )
        main_module.run_cache_update()
        assert calls == [
            ["/fake/python3", main_module.BUILD_SCRIPT],
            ["/fake/python3", main_module.PROCESS_SCRIPT],
        ]

    def test_runs_real_subprocesses_from_paths_with_spaces(
        self, main_module, monkeypatch, tmp_path
    ):
        scripts = tmp_path / "path with spaces"
        scripts.mkdir()
        for name in ("build", "process"):
            (scripts / f"{name}.py").write_text(
                "from pathlib import Path\n"
                "import sys\n"
                "Path(__file__).with_suffix('.txt').write_text(sys.executable)\n"
            )
        monkeypatch.setattr(main_module, "PY_CALL", sys.executable)
        monkeypatch.setattr(main_module, "BUILD_SCRIPT", str(scripts / "build.py"))
        monkeypatch.setattr(main_module, "PROCESS_SCRIPT", str(scripts / "process.py"))
        main_module.run_cache_update()
        assert (scripts / "build.txt").read_text() == sys.executable
        assert (scripts / "process.txt").read_text() == sys.executable

    def test_exits_on_failure(self, main_module, monkeypatch):
        calls = {"n": 0}

        def fake_run(cmd):
            calls["n"] += 1
            return _fzf_pick("", returncode=1 if calls["n"] == 1 else 0)

        monkeypatch.setattr(main_module, "PY_CALL", "/fake/python3")
        monkeypatch.setattr(main_module.subprocess, "run", fake_run)
        with pytest.raises(SystemExit):
            main_module.run_cache_update()
        assert calls["n"] == 1


class TestOpenHistoryPicker:
    """open_history_picker: fzf picker of past queries."""

    def test_empty_history_prints_message(self, main_module):
        main_module.SEARCH_HISTORY.clear()
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"):
            result = main_module.open_history_picker()
        assert result is None

    def test_missing_fzf_returns_none(self, main_module):
        main_module.SEARCH_HISTORY.clear()
        main_module.SEARCH_HISTORY.append(("test query", "01/01/2025 00:00Z"))
        with patch("shutil.which", lambda b: None):
            result = main_module.open_history_picker()
        assert result is None

    def test_picks_query(self, main_module):
        main_module.SEARCH_HISTORY.clear()
        main_module.SEARCH_HISTORY.append(("jwt auth", "01/01/2025 12:00Z"))
        main_module.SEARCH_HISTORY.append(("sqlite fts5", "01/02/2025 13:00Z"))
        proc = _fzf_pick(" 2. 01/02/2025 13:00Z  sqlite fts5\n")
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            result = main_module.open_history_picker()
        assert result == "sqlite fts5"

    def test_cancel_returns_none(self, main_module):
        main_module.SEARCH_HISTORY.clear()
        main_module.SEARCH_HISTORY.append(("test query", "01/01/2025 00:00Z"))
        proc = _fzf_pick("", returncode=130)
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            result = main_module.open_history_picker()
        assert result is None


class TestRequireChDirs:
    """require_ch_dirs: exits if ~/.ch/ or ~/.ch/tmp/ don't exist."""

    def test_missing_ch_dir_exits(self, main_module, monkeypatch):
        monkeypatch.setattr(main_module, "CH_DIR", "/nonexistent/.ch")
        monkeypatch.setattr(main_module, "CHATS_SOURCE_DIR", "/nonexistent/.ch/tmp")
        # both dirs don't exist -> exits on first check
        monkeypatch.setattr(os.path, "isdir", lambda p: False)
        with pytest.raises(SystemExit):
            main_module.require_ch_dirs()

    def test_missing_chats_dir_exits(self, main_module, monkeypatch):
        existing = set()

        def fake_isdir(p):
            return p in existing

        monkeypatch.setattr(main_module, "CH_DIR", "/fake/.ch")
        monkeypatch.setattr(main_module, "CHATS_SOURCE_DIR", "/fake/.ch/tmp")
        existing.add("/fake/.ch")  # CH_DIR exists
        # CHATS_SOURCE_DIR does not exist
        monkeypatch.setattr(os.path, "isdir", fake_isdir)
        with pytest.raises(SystemExit):
            main_module.require_ch_dirs()


class TestOpenExplorer:
    """open_explorer: parses fzf --expect output and dispatches actions."""

    @pytest.mark.skipif(shutil.which("fzf") is None, reason="requires fzf")
    @pytest.mark.parametrize("is_search", [False, True])
    @pytest.mark.parametrize(
        "query, expected_ids",
        [("chsess", [98765, 87654]), ("11/14/2023", [98765]), ("98765", [])],
    )
    def test_real_fzf_filters_visible_fields(
        self, main_module, monkeypatch, is_search, query, expected_ids
    ):
        import explorer_preview

        monkeypatch.setattr(
            explorer_preview,
            "render_explorer_preview_with_conn",
            lambda *args: "preview",
        )
        meta = {
            98765: {
                "file_path": "/tmp/ch_session_1700000000.json",
                "last_message_epoch": 1700000000,
            },
            87654: {
                "file_path": "/tmp/ch_session_1701000000.json",
                "last_message_epoch": 1701000000,
            },
        }
        with patch.object(
            main_module.subprocess, "run", return_value=_fzf_pick("", 130)
        ) as launch:
            main_module.open_explorer(
                list(meta), MagicMock(), meta, is_search=is_search
            )
        cmd = launch.call_args.args[0]
        rows = launch.call_args.kwargs["input"]
        env = os.environ.copy()
        env.pop("FZF_DEFAULT_OPTS", None)
        env.pop("FZF_DEFAULT_OPTS_FILE", None)
        result = subprocess.run(
            [*cmd, f"--filter={query}"],
            input=rows,
            capture_output=True,
            text=True,
            env=env,
            timeout=5,
        )
        assert result.returncode == (0 if expected_ids else 1), result.stderr
        assert [
            int(line.split("\t")[0]) for line in result.stdout.splitlines()
        ] == expected_ids

    def test_enter_key_dispatches_action_open_in_ch(self, main_module, monkeypatch):
        # fzf with --expect outputs an empty string on line 1 when Enter is pressed
        proc = _fzf_pick("\n1\t001  01/01/2025 00:00Z  ch_session_1.json\n")
        called = []
        monkeypatch.setattr(
            main_module,
            "action_open_in_ch",
            lambda cids, conn, meta, multi: called.append((cids, multi)) or True,
        )
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            meta = {1: {"file_path": "/tmp/ch_session_1.json"}}
            main_module.open_explorer([1], MagicMock(), meta)
        assert called == [([1], False)]

    def test_ctrl_v_dispatches_action_view_editor(self, main_module, monkeypatch):
        proc = _fzf_pick("ctrl-v\n1\t001  01/01/2025 00:00Z  ch_session_1.json\n")
        called = []
        monkeypatch.setattr(
            main_module,
            "action_view_editor",
            lambda cid, conn, meta: called.append(cid),
        )
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            meta = {1: {"file_path": "/tmp/ch_session_1.json"}}
            main_module.open_explorer([1], MagicMock(), meta)
        assert called == [1]

    def test_ctrl_y_dispatches_action_copy_filenames(self, main_module, monkeypatch):
        proc = _fzf_pick("ctrl-y\n1\t001  01/01/2025 00:00Z  ch_session_1.json\n")
        called = []
        monkeypatch.setattr(
            main_module, "action_copy_filenames", lambda cids, meta: called.append(cids)
        )
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            meta = {1: {"file_path": "/tmp/ch_session_1.json"}}
            main_module.open_explorer([1], MagicMock(), meta)
        assert called == [[1]]

    def test_ctrl_s_dispatches_action_save_downloads(self, main_module, monkeypatch):
        proc = _fzf_pick("ctrl-s\n1\t001  01/01/2025 00:00Z  ch_session_1.json\n")
        called = []
        monkeypatch.setattr(
            main_module,
            "action_save_downloads",
            lambda cids, conn, meta: called.append(cids),
        )
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", return_value=proc
        ):
            meta = {1: {"file_path": "/tmp/ch_session_1.json"}}
            main_module.open_explorer([1], MagicMock(), meta)
        assert called == [[1]]

    def test_dynamic_rank_padding(self, main_module, monkeypatch):
        """Rank numbers dynamically pad to match the total count digits (min 3)."""
        captured_lines = []

        def fake_run(cmd, input="", **kwargs):
            captured_lines.extend(input.splitlines())
            proc = MagicMock()
            proc.returncode = 0
            proc.stdout = "\n"
            return proc

        meta = {i: {"file_path": f"/tmp/ch_session_{i}.json"} for i in range(1, 1001)}
        with patch("shutil.which", lambda b: "/usr/local/bin/fzf"), patch(
            "subprocess.run", side_effect=fake_run
        ):
            # 1000 items -> 4 digits (0001 to 1000)
            main_module.open_explorer(list(range(1, 1001)), MagicMock(), meta)

        assert "1\t0001  " in captured_lines[0]
        assert "1000\t1000  " in captured_lines[-1]


class TestMainLoop:
    """main() must terminate cleanly on /exit and EOFError."""

    def test_real_modules_boot_and_exit(
        self, main_module, monkeypatch, db_with_chats, tmp_path
    ):
        import build
        import pricing
        from retrieve import cache, search, spinner

        monkeypatch.setattr(main_module, "prompt_update_cache", lambda: False)
        monkeypatch.setattr(build, "get_connection", lambda: db_with_chats)
        monkeypatch.setattr(
            cache, "EMBEDDINGS_CACHE_PATH", str(tmp_path / "vectors.npz")
        )
        monkeypatch.setattr(pricing, "warm", lambda: None)
        monkeypatch.setattr(search, "warm_connections", lambda: None)
        monkeypatch.setattr(spinner, "start_startup_spinner", lambda *args: None)
        monkeypatch.setattr(spinner, "stop_startup_spinner", lambda: None)
        monkeypatch.setattr("builtins.input", lambda prompt: "/exit")
        assert main_module.main() == 0

    def test_exit_command_terminates(self, main_module, monkeypatch):
        inputs = iter(["/exit"])

        def fake_input(prompt):
            return next(inputs)

        monkeypatch.setattr(main_module, "require_ch_dirs", lambda: None)
        monkeypatch.setattr(main_module, "prompt_update_cache", lambda: False)
        monkeypatch.setattr(main_module, "print_banner", lambda: None)
        # stub the heavy imports inside main()
        fake_conn = MagicMock()
        fake_session = MagicMock()
        monkeypatch.setattr(main_module, "_drain_stdin", lambda: None)

        # We need to stub the heavy import section of main()
        # Since main() does imports inside, we mock the import system
        # by patching the builtins
        with patch("builtins.input", fake_input):
            # main() will try to import heavy modules - we need to prevent that
            # by patching the import machinery
            result, _ = self._run_main_with_mocks(
                main_module, monkeypatch, fake_conn, fake_session
            )
        assert result == 0

    def test_stats_returns_to_prompt_without_searching(self, main_module, monkeypatch):
        conn = MagicMock()
        print_stats = MagicMock()
        monkeypatch.setattr(main_module, "require_ch_dirs", lambda: None)
        monkeypatch.setattr(main_module, "prompt_update_cache", lambda: False)
        monkeypatch.setattr(main_module, "print_banner", lambda: None)
        monkeypatch.setattr(main_module, "print_stats", print_stats)
        monkeypatch.setattr(main_module, "_drain_stdin", lambda: None)
        with patch("builtins.input", side_effect=[" /stats ", "/STATS", "/exit"]):
            result, _ = self._run_main_with_mocks(
                main_module, monkeypatch, conn, MagicMock()
            )
        assert result == 0
        assert print_stats.call_count == 2
        print_stats.assert_called_with(conn)
        assert main_module.SEARCH_HISTORY == []
        conn.close.assert_called_once()

    def _run_main_with_mocks(self, main_module, monkeypatch, fake_conn, fake_session):
        """Helper: run main() with mocked heavy imports.

        Returns a dict of captured callables keyed by name so individual tests
        can assert on what main() actually invoked (e.g. warm in a thread).
        """
        import builtins

        captured = {"warm": None, "warm_connections": None}
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name.startswith("retrieve") or name in (
                "build",
                "config",
                "pricing",
                "explorer_preview",
            ):
                mod = MagicMock()
                # Set up specific attributes that main() uses
                if name == "retrieve.spinner":
                    mod.start_startup_spinner = lambda *a: None
                    mod.stop_startup_spinner = lambda *a: None
                    mod.Spinner = MagicMock()
                if name == "build":
                    mod.get_connection = lambda: fake_conn
                    mod.backfill_message_epochs = lambda c: None
                    mod.backfill_archived = lambda c: None
                if name == "config":
                    mod.TOP_K = 5
                    mod.NUM_EXPANSIONS = 3
                    mod.DB_PATH = "/fake/db"
                    mod.PREVIEW_BATCH = 500
                if name == "pricing":

                    def _warm():
                        captured["warm"] = "called"

                    mod.warm = _warm
                if name == "retrieve.cache":
                    mod.ensure_fts = lambda c: None
                    mod.load_vectors = lambda c: ([], MagicMock(), {})
                if name == "retrieve.search":

                    def _warm_conn():
                        captured["warm_connections"] = "called"

                    mod.search = lambda s, q: ([], {})
                    mod.warm_connections = _warm_conn
                if name == "retrieve.state":
                    mod.Session = MagicMock(return_value=fake_session)
                if name == "retrieve.cmds.ls":
                    mod.list_chats_by_recency = lambda *a: []
                return mod
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        return main_module.main(), captured


class TestWarmInBackground:
    """warm() and warm_connections() must run in daemon threads, not on the
    main thread, so a slow pricing catalog fetch never blocks boot."""

    def test_warm_is_threaded_not_synchronous(self, main_module, monkeypatch):
        """warm() is dispatched via threading.Thread, never called directly on
        the main thread. Captures the Thread target and asserts it is warm,
        and that the main thread did NOT call warm() itself."""
        import threading

        thread_targets = []
        warm_calls = []

        class CapturingThread:
            def __init__(self, target=None, daemon=None, **kwargs):
                self._target = target
                self._daemon = daemon
                thread_targets.append(target)

            def start(self):
                # do not actually run; just record the target
                pass

            def join(self, timeout=None):
                pass

            @property
            def target(self):
                return self._target

            def is_alive(self):
                return False

        def fake_input(prompt):
            raise EOFError

        monkeypatch.setattr(main_module, "require_ch_dirs", lambda: None)
        monkeypatch.setattr(main_module, "prompt_update_cache", lambda: False)
        monkeypatch.setattr(main_module, "print_banner", lambda: None)
        monkeypatch.setattr(main_module, "_drain_stdin", lambda: None)
        monkeypatch.setattr(main_module.threading, "Thread", CapturingThread)

        fake_conn = MagicMock()
        fake_session = MagicMock()

        import builtins

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name.startswith("retrieve") or name in (
                "build",
                "config",
                "pricing",
                "explorer_preview",
            ):
                mod = MagicMock()
                if name == "retrieve.spinner":
                    mod.start_startup_spinner = lambda *a: None
                    mod.stop_startup_spinner = lambda *a: None
                    mod.Spinner = MagicMock()
                if name == "build":
                    mod.get_connection = lambda: fake_conn
                    mod.backfill_message_epochs = lambda c: None
                    mod.backfill_archived = lambda c: None
                if name == "config":
                    mod.TOP_K = 5
                    mod.NUM_EXPANSIONS = 3
                    mod.DB_PATH = "/fake/db"
                    mod.PREVIEW_BATCH = 500
                if name == "pricing":

                    def _warm():
                        warm_calls.append("main-thread")

                    mod.warm = _warm
                if name == "retrieve.cache":
                    mod.ensure_fts = lambda c: None
                    mod.load_vectors = lambda c: ([], MagicMock(), {})
                if name == "retrieve.search":
                    mod.search = lambda s, q: ([], {})
                    mod.warm_connections = lambda: None
                if name == "retrieve.state":
                    mod.Session = MagicMock(return_value=fake_session)
                if name == "retrieve.cmds.ls":
                    mod.list_chats_by_recency = lambda *a: []
                return mod
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        with patch("builtins.input", fake_input):
            main_module.main()

        # warm was handed to a Thread, not called on the main thread
        assert warm_calls == [], "warm() was called on the main thread (blocking boot)"
        assert any(
            t is not None and t.__name__ == "_warm" for t in thread_targets
        ), "warm() was not dispatched to a background thread"

    def test_warm_connections_is_threaded(self, main_module, monkeypatch):
        """warm_connections() is also dispatched via threading.Thread (the
        pre-existing behavior must be preserved)."""
        thread_targets = []

        class CapturingThread:
            def __init__(self, target=None, daemon=None, **kwargs):
                thread_targets.append(target)

            def start(self):
                pass

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        def fake_input(prompt):
            raise EOFError

        monkeypatch.setattr(main_module, "require_ch_dirs", lambda: None)
        monkeypatch.setattr(main_module, "prompt_update_cache", lambda: False)
        monkeypatch.setattr(main_module, "print_banner", lambda: None)
        monkeypatch.setattr(main_module, "_drain_stdin", lambda: None)
        monkeypatch.setattr(main_module.threading, "Thread", CapturingThread)

        fake_conn = MagicMock()
        fake_session = MagicMock()

        import builtins

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name.startswith("retrieve") or name in (
                "build",
                "config",
                "pricing",
                "explorer_preview",
            ):
                mod = MagicMock()
                if name == "retrieve.spinner":
                    mod.start_startup_spinner = lambda *a: None
                    mod.stop_startup_spinner = lambda *a: None
                    mod.Spinner = MagicMock()
                if name == "build":
                    mod.get_connection = lambda: fake_conn
                    mod.backfill_message_epochs = lambda c: None
                    mod.backfill_archived = lambda c: None
                if name == "config":
                    mod.TOP_K = 5
                    mod.NUM_EXPANSIONS = 3
                    mod.DB_PATH = "/fake/db"
                    mod.PREVIEW_BATCH = 500
                if name == "pricing":
                    mod.warm = lambda: None
                if name == "retrieve.cache":
                    mod.ensure_fts = lambda c: None
                    mod.load_vectors = lambda c: ([], MagicMock(), {})
                if name == "retrieve.search":

                    def _warm_conn():
                        pass

                    mod.search = lambda s, q: ([], {})
                    mod.warm_connections = _warm_conn
                if name == "retrieve.state":
                    mod.Session = MagicMock(return_value=fake_session)
                if name == "retrieve.cmds.ls":
                    mod.list_chats_by_recency = lambda *a: []
                return mod
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        with patch("builtins.input", fake_input):
            main_module.main()

        assert any(
            t is not None and t.__name__ == "_warm_conn" for t in thread_targets
        ), "warm_connections() was not dispatched to a background thread"


class TestActionSaveDownloads:
    """action_save_downloads: save single chat or merged dump to ~/Downloads."""

    def test_save_single_active_chat(self, main_module, monkeypatch, tmp_path):
        # set up fake meta and conn
        chat_path = tmp_path / "ch_session_1740001234.json"
        chat_path.write_text('{"messages":[]}')

        meta = {
            1: {
                "file_path": str(chat_path),
                "archived": False,
            }
        }
        conn = MagicMock()

        downloads_dir = tmp_path / "Downloads"
        monkeypatch.setattr(
            main_module.os.path,
            "expanduser",
            lambda p: str(downloads_dir) if p == "~/Downloads" else p,
        )
        # mock the import inside the function
        from retrieve.cmds.dump import unique_path as real_unique_path

        monkeypatch.setattr(
            "os.path.expanduser",
            lambda p: str(downloads_dir) if p == "~/Downloads" else p,
        )

        result = main_module.action_save_downloads([1], conn, meta)
        saved_files = list(downloads_dir.glob("*.json"))
        assert len(saved_files) == 1
