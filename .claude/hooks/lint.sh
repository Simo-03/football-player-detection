#!/bin/bash
# Stop hook: lint-fix and format src/. Unfixable lint errors go back to Claude.
input=$(cat)
cd "$CLAUDE_PROJECT_DIR" || exit 1

output=$(uv run ruff check src/ --fix 2>&1 && uv run ruff format src/ 2>&1) && exit 0

echo "$output" >&2
# Already retried once: report the errors without blocking, to avoid a loop.
[ "$(jq -r '.stop_hook_active // false' <<<"$input")" = "true" ] && exit 1
exit 2
