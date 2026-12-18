#!/usr/bin/env bash
set -euo pipefail

# Scoped strictly to this single command (no export into caller shell).
MODAL_PROFILE=capstan uv run modal run --detach src/bowsprit/gate0/combined_probe.py "$@"
