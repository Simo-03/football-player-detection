#!/bin/bash
# PreToolUse(Bash) hook: project commands and installs must go through uv.
cmd=$(jq -r '.tool_input.command // empty')

if grep -qE '(^|[;&|(])[[:space:]]*(pip3?[[:space:]]+install|python3?[[:space:]]+(main\.py|-m[[:space:]]+src))' <<<"$cmd"; then
  echo "This project uses uv. Use 'uv run python ...' to run code and 'uv add' or 'uv sync' to install." >&2
  exit 2
fi
exit 0
