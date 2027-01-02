# CLAUDE.md

Extended OpenAI Conversation is a Home Assistant custom component that extends the built-in OpenAI Conversation integration: an OpenAI-compatible model (OpenAI, Azure OpenAI, compatible servers) drives Home Assistant through configurable functions and skills.

## Commands

Develop locally in a Python 3.14 virtual environment holding the dependencies CI installs:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
bash .github/scripts/install_deps.sh stable && pip install ruff mypy

pytest tests/
ruff check custom_components/
ruff format --check custom_components/
mypy custom_components/extended_openai_conversation
```

With Docker, no local setup is needed: prefix a command with `docker compose run --rm dev`. The header of `compose.yaml` also covers a local Home Assistant and before/after instances of a pull request.

CI tests against both stable and dev Home Assistant. Dependency versions follow what each Home Assistant release declares (`.github/scripts/install_deps.sh`), so they are resolved there instead of pinned by hand.

## Architecture

Source is under `custom_components/extended_openai_conversation/`.

- **Conversation** (`conversation.py`) builds the system prompt from exposed entities and skills; the tool-call loop is in `entity.py`.
- **AI Task** (`ai_task.py`) shares that loop with no function tools, returning structured output.
- **Functions** (`functions/`) are what the model can call, registered by type string in `functions/__init__.py`.
- **Safety limits** on the `bash` and `file` functions (allowed directories, denied commands, size and time limits) are in `const.py`.

## Tests and docs

- `tests/integration/` runs a real Home Assistant with a fake model: add a case there when adding or changing a function.
- `evals/` asks a real model and costs tokens, so it is outside CI and runs only when the maintainer asks: `scripts/pr-env.sh eval`.
- `docs/` is the Mintlify site and the living spec: it describes only current behavior, and git history holds the past. A change in behavior, configuration, services or function types updates `docs/` (and `README.md` where it covers the same thing) in the same PR. `tests/test_docs.py` fails on an undocumented function type, service or option.

## Conventions

- Fix the cause, not the symptom. When that means a restructuring risky enough to matter, say so before doing it
- Add a comment, branch or exception handler only when there is a concrete reason for it; comments explain why, where the code cannot show it
- Git history is read later: each commit makes sense on its own
- Commit messages record the problem, the options considered and why this one was chosen; how it was done is left to the code
- The minimum Home Assistant version is set in `hacs.json`
