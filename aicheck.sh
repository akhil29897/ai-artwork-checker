#!/usr/bin/env bash
# Convenience launcher. Uses the project venv if present, else system python.
# Keeps your current working directory so relative image paths resolve.
DIR="$(cd "$(dirname "$0")" && pwd)"
PYBIN="$DIR/.venv/bin/python"
[ -x "$PYBIN" ] || PYBIN="python3"
exec env PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYBIN" -m aicheck "$@"
