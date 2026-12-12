<div align="center">
  <img src="./docs/assets/icon.png" width="150">
</div>

# index_ch

## About

A small add-on for [Ch](https://github.com/MehmetMHY/ch) that indexes your saved Ch chat history and lets you search it by meaning, not just keywords.

> It reads the chat JSON files that Ch stores under `~/.ch/tmp/`, cleans them, summarizes and embeds each one with OpenAI, and stores everything in a local SQLite database. You can then run a hybrid search (vector & keyword) with LLM reranking to find the chats most relevant to a question.

## Why

Your best AI answers are easy to lose. When chats pile up, exact keyword search is not enough. You remember the idea, the bug, or the decision, but not the wording. `index_ch` retrieves the right conversation anyway.

## Features

- **semantic search**: find conversations by intent and meaning, not just matching words
- **hybrid retrieval**: meaning-based search plus keyword matching for better recall
- **concise summaries**: each chat becomes a readable preview you can scan quickly
- **local cache**: your index and generated metadata are stored on your machine
- **chat browser**: browse recent sessions and jump back in when needed
- **terminal native**: a CLI with a fuzzy-picking TUI, built for keyboard-driven use

## How it works

The project is three scripts, run in order:

1. `build.py` reads the chat JSON files, strips out auto-generated noise (code dumps, file pastes, command output), and stores the cleaned text in `chats.db`. It adds new files and re-ingests any whose contents changed (detected by a content hash), so a resumed chat picks up its new messages. Metadata-only changes, such as image toggles, refresh the stored session without regenerating summaries or embeddings when cleaned text is unchanged. Unchanged files are skipped, so re-running is cheap. A chat whose source file is deleted from `~/.ch/tmp/` is never removed (you paid for its summary and embedding): it is flagged `archived` and kept searchable.

2. `process.py` summarizes each chat with `gpt-6-luna`, condenses that summary into a 1-2 sentence blurb (also `gpt-6-luna`, both with high reasoning) for the search results, and embeds the summary with `text-embedding-3-small`, saving all three back to the database. Each step is skipped when its column is already filled, so it is resumable and re-running never redoes work you already paid for.

3. `retrieve` is an interactive search prompt. It rewrites your query into a few alternative phrasings (query expansion, to widen recall), embeds the original plus the variants in a single batched call with `text-embedding-3-small`, runs vector search and full-text keyword search on each, fuses all the results, reranks the top candidates, and shows the top 5 matches, each with a UTC timestamp from the chat's last message. The two LLM steps run on OpenAI (`gpt-6-luna`, high reasoning for rerank and low for expansion), and embeddings stay on OpenAI.

The application scripts live in `src/`, with `run.py` at the repo root as the launcher for `src/main.py`. `retrieve` is a package (`src/retrieve/`) run via `python3 -m retrieve` with `src/` on the path. The database and a small embeddings cache are stored in `~/.ch/index/`, next to Ch's own local data.

## Setup

Requires Python 3.11 and newer, an [OpenAI API key](https://openai.com/api/) (embeddings, `process.py`, and `retrieve`'s rerank and query expansion), [fzf](https://github.com/junegunn/fzf) (used by the `src/main.py` split-view explorer and `retrieve`'s `/view`, `/copy`, `/run`, `/dump`, `/time`, and `/ls` commands), and [Ch](https://github.com/MehmetMHY/ch) itself on PATH (used by `/run`, `/ls`, and the explorer to resume a session). Model pricing for the cost estimates the scripts print is fetched from the [models.dev](https://models.dev/) API and cached locally for a few days; models.dev is an open-source model catalog maintained by the [Opencode](https://opencode.ai/) CLI team.

Create a virtual environment and install dependencies:

```bash
python3 -m venv env
source env/bin/activate
pip3 install -r requirements.txt
export OPENAI_API_KEY="your-openai-key-here"
```

## Usage

Build and process the database, then search:

```bash
python3 src/build.py
python3 src/process.py
PYTHONPATH=src python3 -m retrieve
```

Run `retrieve` from the `src/` directory, or set `PYTHONPATH=src`.

The easiest way to run the project is through the unified split-view entrypoint:

```bash
python3 run.py
```

The launcher checks the project directory for a usable virtual environment, in order: `env`, `venv`, `.env`, `.venv`. It prints the selected Python path and uses it without requiring activation. If none is found, it uses the Python running `run.py`, which must have the dependencies installed. The launcher works from other directories when given its path. You can also run `python3 src/main.py` directly with your chosen environment active.

On launch, it asks whether to update the cache (`update cache? > no / yes`). Pressing Enter (defaulting to `no`) jumps straight into the search and browse prompt. `Esc`, `Ctrl-C`, or `Ctrl-D` cancels and exits.

Long queries wrap across terminal lines and remain editable. Prompt colors do not count toward the line editor's cursor position.

At the `>` prompt:

- Press **ENTER** with an empty prompt to browse all chats newest to oldest.
- Type a **query** to search your chats by meaning with hybrid search and LLM reranking.
- Press **Up** / **Down** at an empty prompt to recall and edit previously submitted queries (persistent across sessions, stored in `~/.ch/index/query_history`).
- Type `/history` or `/hist` to fuzzy-pick and re-run a past query from your session.
- Type `/stats` to see index counts and a rough full-rebuild estimate with a 15% budget buffer.
- Type `/help` or `/h` to display the banner and commands.
- Type `/exit`, `/quit`, `quit`, `exit`, or `:q` to exit.

The `/stats` counts include archived chats and reflect the last cache update, not a live scan of Ch's files. The cost estimate covers rebuilding every non-empty indexed chat, including archived chats; it is not historical spending or the cost of the next incremental update. It uses a one-time sample of 15 chats collected on December 5, 2026, including reasoning usage and one long map-reduce chat, plus cached model prices. It assumes standard rates and does not account for cached-input discounts, context-tier pricing, or retries. The `Estimate Rebuild` row shows only the estimate with the 15% buffer applied. This is a budget allowance, not an accuracy guarantee.

Stats are printed without section headings or indentation. Labels are yellow, chat counts are uncolored, and the buffered rebuild estimate is red. If the estimate cannot be calculated, the row displays `?`.

`/stats` makes no API calls, does not process chats, and does not refresh the pricing cache. It may use stale cached prices if a refresh is unavailable. The estimate shows `?` if prices or stored summaries are unavailable, or if the model, provider, reasoning effort, chunk limit, or any part of `process.py` changes from the sampled configuration. An empty index shows zero.

Both search and browse open a unified split-view explorer with a live side-by-side transcript preview and direct keyboard actions:

- **Type**: fuzzy-filter the current list by its displayed rank, date, or filename. This does not search the preview text or run a new semantic query. Return to the `>` prompt to search chat contents again.
- **Enter**: open the chat in [Ch](https://github.com/MehmetMHY/ch) (`ch -f <file>`), or merge selected chats chronologically and open them in Ch if multiple are selected.
- **Ctrl-V**: open the full transcript in `$EDITOR` (falls back to `vim`).
- **Ctrl-Y**: copy the selected filename(s) to the clipboard.
- **Ctrl-S**: save the chat JSON (or merged multi-chat dump) to `~/Downloads/`.
- **Tab**: toggle multi-select for merging or batch operations.
- **Alt-j** / **Alt-k** (or **Alt-d** / **Alt-u**): scroll / page the preview pane.
- **Esc** / **Ctrl-C** / **Ctrl-D**: return cleanly to the prompt.

You can also run the underlying pipeline steps individually.

Build and process the database:

```bash
python3 src/build.py
python3 src/process.py
```

Or run the traditional interactive search prompt directly:

```bash
PYTHONPATH=src python3 -m retrieve
```

At the `retrieve` prompt:

- Type a question to get the top matching chats with short summaries.
- Type `/view` or `/v` to fuzzy-pick one of the latest results with fzf and open its summary plus full raw transcript in `$EDITOR`. Add a number to skip the picker, e.g. `/v 2`.
- Type `/copy` or `/c` to fuzzy-pick one of the latest results and copy its chat filename (`ch_session_<epoch>.json`) to the clipboard. Add a number to skip the picker, e.g. `/c 2`.
- Type `/run` or `/r` to fuzzy-pick one of the latest results and resume it in [Ch](https://github.com/MehmetMHY/ch) (`ch -f <file>`). Add a number to skip the picker, e.g. `/r 2`. Requires `ch` on PATH.
- Type `/dump` or `/d` to fuzzy-pick (multi-select) one or more of the latest results and merge their messages into a single ch-resumable chat log. Chats are ordered oldest to newest, each chat's messages stay together in order, and every message is tagged with which original file it came from. Pass numbers to skip the picker, e.g. `/dump 1 3 5`. After selecting, a second fzf menu asks what to do with the merged log: `Save to $HOME/Downloads/` saves it to `~/Downloads/index_ch_dump_<chat_count>_<epoch>.json`, `Load into Ch (Temporary)` resumes it in [Ch](https://github.com/MehmetMHY/ch) from a temp file that is deleted when you exit, `Load in Ch & save to Downloads` resumes it and then moves the file to `~/Downloads`, and `Exit/Cancel` does nothing. Unreadable files are skipped with a warning.
- Type `/ls` to list all chats newest to oldest in fzf, one line per chat (`[08/10/26•01:55Z] short summary`) with a right-side preview. The 500 most recent previews are precomputed in parallel before fzf opens so the top is instant to browse, and the rest fill in the background. Press Enter to pick a chat, then choose: open it in [Ch](https://github.com/MehmetMHY/ch) (`ch -f <file>`), copy its filename to the clipboard, or cancel. Respects the active `:archived` toggle and `/time` filter. Requires `fzf` and `ch` on PATH.
- Type `/time` or `/t` to fzf-pick a time window: a rolling window (past 1 day, 3 days, week, month, year), all time, or `Custom` to open an interactive UTC calendar and pick an exact start/end range. Set it directly with `/time 1d`, `/time 3d`, `/time 1w`, `/time 1m`, `/time 1y`, `/time custom` (opens the calendar), or `/time all` to clear it. The filter persists across queries (shown in the prompt as `[1w]>` or `[custom]>`) and scopes every search to chats within that window, based on the time of each chat's last message.
- Type `/len` or `/l` to show the current result count, or `/len <n>` (e.g. `/len 10`) to set how many results are shown per search, from 1 to 25 (default 5). Anything else prints a usage message and leaves the count unchanged.
- Type `:fast` to toggle the LLM reranker off for quicker, keyword-and-vector-only results.
- Type `:expand` to toggle LLM query expansion off (skips the query-rewrite step, which is slightly faster and cheaper but has narrower recall).
- Type `:archived` to toggle showing chats whose source file is gone from `~/.ch/tmp/` (kept and flagged `archived` by `build.py`). They are hidden by default, so toggle this on to search and view chats you paid to embed even after Ch drops the source file. `/run` and `/dump` warn or skip them since the file is gone, but `/view` still works (the transcript is cached in the DB).
- Type `/purge` to permanently delete all archived chats at once (fzf-confirm, the only path that drops paid rows). Useful once you are sure you no longer want the dead-source chats around.
- Type `/help` or `/h` to list all commands.
- Type `quit`, `exit`, `:q`, or `/q` to exit.

## Website

A small project website lives in `./docs/` and gives a lighter, more polished introduction to `index_ch`. It is a good place to start if you want the high-level idea, the main features, and a quick overview of how the project works without reading the full CLI docs first.

Run it locally with the included dev server (opens your browser, `Ctrl-C` to stop):

```bash
python3 docs/run.py
```

`docs/run.py` is a standalone HTTP server (no dependencies) that serves `docs/index.html` and its `docs/assets/`. It is unrelated to the root `run.py`, which launches the CLI.

## Notes

- Ch's native images are retained in cached session JSON and merged dumps, with image IDs kept distinct between source chats. Merged dumps inherit the newest chat's global image-sending setting; when that setting is on, images from paused source chats are kept individually disabled. Existing individual disabled settings are preserved. Ch enforces its configured image limits when sending the merged session.
- Search and summaries remain text-only: image bytes are not sent to indexing models. You can search the conversation's descriptions of an image, not its pixels.
- The path to the Ch chats (`~/.ch/tmp/`) is fixed and never modified.
- `src/main.py` and the other `src/` scripts require both `~/.ch/` and `~/.ch/tmp/` to already exist. Run Ch first if either directory is missing.
- Each result shows a UTC timestamp (e.g. `Jul 27, 2025 09:45 UTC`) taken from the chat's last message, so resumed sessions sort and filter by when they were actually last used. It falls back to the epoch in the filename (`ch_session_<epoch>.json`) for chats with no messages.
- `process.py` runs many requests in parallel. Set the worker count with `WORKERS=128 python3 src/process.py`.
- If a chat fails to process, the error is recorded in the database and skipped on later runs. Retry those with `RETRY_ERRORS=1 python3 src/process.py`.
- Chats larger than the model input limit are summarized with a map-reduce pass (summarize each chunk, then summarize the summaries).
- Code formatting is handled by [fm](https://github.com/MehmetMHY/fm), a versatile CLI formatter for shell, Python, JavaScript, C/C++, Go, Rust, Swift, and more.

## Tests

A local unit test suite lives in `tests/` and runs with `python3 -m pytest`. The tests make no API calls: all OpenAI interactions are mocked, DB tests use in-memory SQLite, and filesystem tests use temp dirs. The suite covers pure functions (truncation, RRF fusion, epoch parsing, noise filtering), defensive validation (hallucinated ID dropping in rerank, graceful fallbacks in query expansion), DB operations (migrations, FTS5, embeddings cache), and command handlers (`/stats` counts and rebuild estimate, `/len` range validation, `/time` token parsing, `/purge` confirmation gate, `/dump` merge ordering).

## License

This project is licensed under the **MIT License**. See [LICENSE](./LICENSE) for details.
