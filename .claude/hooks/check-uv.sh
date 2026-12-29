#!/bin/bash
# SessionStart hook: warn if uv is missing. Installs nothing.
command -v uv >/dev/null 2>&1 && exit 0

msg="uv is not on PATH. This project and its hooks need it. Install instructions: https://docs.astral.sh/uv/"
printf '{"systemMessage":"%s","hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":"%s"}}\n' "$msg" "$msg"
