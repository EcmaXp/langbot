# AGENTS.md

This file provides guidance to Claude Code when working with the Langbot Discord bot.

## Overview

Langbot is a Discord bot that provides AI-powered chat functionality using multiple language models (OpenAI, Anthropic Claude, Google Gemini) through Pydantic AI.

## Quick Start

1. Install dependencies: `uv sync --frozen`
2. Set required environment variables
3. Run locally: `uv run langbot`
4. For development: `uv run reloader langbot` (auto-reload)

## Architecture

### Core Components

- **Entry Point** (`__main__.py`): Starts the bot with uvloop for performance
- **Bot Setup** (`bot.py`): Hikari GatewayBot configuration and event listeners
- **Chat Handler** (`chatgpt.py`): Message processing and Pydantic AI integration
- **Attachments** (`attachment.py`): Image and text file handling with size limits
- **Configuration** (`options.py`): Pydantic settings and policy management

### Message Processing Flow

1. **Receive**: Check if message is from bot (prevent loops)
2. **Validate**: Apply rate limits and permission checks
3. **Context**: Fetch reply chains and attachments
4. **Process**: Send to appropriate AI model
5. **Respond**: Stream or send complete response

## Key Component Reference

### Chat Handler (`chatgpt.py`)

- `on_message_create()`: Message entry point
- `fetch_referenced_messages()`: Reply context retrieval
- `fetch_attachments()`: Sorts files into texts, images, and skipped ones, which the answer names

### Attachment Processing (`attachment.py`)

- Images: Only for the models in `ALLOWED_IMAGE_MODELS`. Sent as a Discord link, or as bytes when `DISCORD_URL_ALLOWED` is false
- Text files: Extracted with encoding detection
- Enforces size/type limits from policy configuration

### Pydantic AI Integration

- `pydantic_ai.Agent` constructed once per model string and memoized via `functools.cache`
- `Agent.run(user_prompt, message_history, instructions, model_settings)` is the only call site
- Internal `Chat.history` keeps OpenAI-style dicts; converted to `ModelMessage` objects at the call boundary by `_split_history`
- Multimodal content uses `ImageUrl` / `BinaryContent` from `pydantic_ai`
- Token usage read from `result.usage` (`input_tokens` / `output_tokens`)
- Truncation detected via `result.all_messages()[-1].finish_reason == "length"`

## Configuration

### Environment Variables

All configuration uses `LANGBOT_` prefix with `__` for nested settings.

**Required:**

- `LANGBOT_DISCORD_TOKEN`: Discord bot token
- `LANGBOT_CHAT_MODEL`: Pydantic AI provider:model identifier (e.g., `openai-responses:gpt-6.3-astra`, `anthropic:claude-opus-5-6`, `google:gemini-helium`)
- API keys based on chosen provider (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY)

**Policy Defaults** (`kubernetes/langbot-policy.yaml` overrides some for all bots):

- `LANGBOT_POLICY__ALLOWED_IMAGE_MODELS`: `["gpt-4o", "gpt-4o-2024-05-13"]`, compared with the whole `LANGBOT_CHAT_MODEL`
- `LANGBOT_POLICY__DISCORD_URL_ALLOWED`: true
- `LANGBOT_POLICY__INPUT_TOKEN_LIMIT`: 65536
- `LANGBOT_POLICY__OUTPUT_TOKEN_LIMIT`: 32768
- `LANGBOT_POLICY__MESSAGE_FETCH_LIMIT`: 64
- `LANGBOT_POLICY__MAX_ATTACHMENT_COUNT`: 3
- `LANGBOT_POLICY__MAX_TEXT_FILE_SIZE`: 3072 (3KB)
- `LANGBOT_POLICY__MAX_IMAGE_FILE_SIZE`: 10485760 (10MB)

## Development Guidelines

### Critical Discord Patterns

1. **Always check bot messages first** - Prevents infinite message loops
2. **All Discord operations must be async** - Synchronous calls will fail
3. **Wrap event handlers in try/except** - Uncaught exceptions crash the bot
4. **Use hikari event types** - Provides proper type hints and attributes

### Code Standards

- Python 3.15+ with comprehensive type hints
- Async/await for all I/O operations
- Pydantic for data validation
- Import order: future annotations → standard library → third-party → local
- Error handling: specific exceptions before general Exception
- Format with `ruff format`, lint with `ruff check`

### Testing Requirements

Before committing changes, run `uv run pytest`, `uv run ruff check`, and `uv run ruff format --check`. The tests need no key and no network: `tests/conftest.py` fakes Discord and the model, and `tests/test_manifests.py` runs each bot with the variables of its manifest.

## Update the bots

The bots are `langbot-claude-opus`, `langbot-gemini-flash`, and `langbot-openai-gpt`. `IMAGE` stands for `registry-t1.deer-neon.ts.net/langbot`, and `kubectl` for `kubectl --context sigsrv-t1 -n langbot`.

1. Packages: run `uv lock --upgrade && uv sync`. If a new model needs a newer Pydantic AI, raise its minimum version in `pyproject.toml`
2. Models: in `kubernetes/<bot>.yaml`, replace the name in the three `model` labels and in `LANGBOT_CHAT_MODEL`, and in `LANGBOT_POLICY__ALLOWED_IMAGE_MODELS` if the bot has it. A stale name there turns images off
3. Run the checks from "Testing Requirements"
4. Write down the digest of the running image for a rollback: `docker buildx imagetools inspect IMAGE:latest`
5. Build: `docker buildx build --pull --platform linux/amd64 -t IMAGE:latest --load .`. Then `docker run --rm --platform linux/amd64 IMAGE:latest` must stop at the missing `discord_token` and `chat_model`, not earlier
6. Push after a good build only: `docker push IMAGE:latest`. Do not use `kubernetes/restart-langbot.sh`: it restarts all bots even when the build failed
7. If a manifest changed, plan and apply the OpenTofu stack in the parent folder. A new model name also changes `spec.selector`, which Kubernetes cannot change in place, and the plan does not say so. Add `-replace='kubectl_manifest.this["/apis/apps/v1/namespaces/langbot/deployments/<bot>"]'` for each such bot
8. Restart one bot at a time: `kubectl rollout restart deployment/<bot>`, then `kubectl rollout status deployment/<bot>`. An apply does not restart a bot for a new `latest` or a changed ConfigMap
9. Check each bot: `kubectl exec deployment/<bot> -- /app/.venv/bin/python -m langbot.smoke`. This makes one paid call, or two when the bot takes images. It prints JSON, and exits with 1 on a failure. It asks about an image only when the bot takes images, sends it as bytes, and does not test Discord. So send one image to such a bot too

To roll back the image, run `docker buildx imagetools create -t IMAGE:latest IMAGE@sha256:<old digest>` and restart. To roll back a model, revert the manifest and repeat step 7.

## Commit Guidelines

Follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` New features
- `fix:` Bug fixes
- `chore:` Maintenance tasks
- `refactor:` Code restructuring
- `docs:` Documentation changes
- Breaking changes: `feat!:` or `fix!:`

**Important:** If the commit involves complex changes, write a detailed message explaining what was changed and why. For simple, self-explanatory commits, the description can be left empty.

**Examples:**

- `feat: add Claude 3.5 support`
- `fix: handle empty messages`
- `chore: update dependencies`
- `refactor: simplify attachment handling`
- `docs: update setup instructions`

## Common Issues & Solutions

- **Discord operations fail silently**: Missing `await` → Always use async/await
- **Bot freezes**: Blocking I/O → Use aiohttp, not requests
- **Bot crashes**: Unhandled exceptions → Wrap handlers in try/except
- **Memory leaks**: Large attachments not cleaned → Clean up after processing
- **Rate limit errors**: Too many requests → Use built-in rate limiters
- **Model not found**: Check model name format → Pydantic AI uses `provider:model` (e.g., `openai-responses:gpt-6.3-astra`, `anthropic:claude-opus-5-6`, `google:gemini-helium`)
