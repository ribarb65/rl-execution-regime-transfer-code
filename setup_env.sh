#!/usr/bin/env bash
# Rebuild the exact experiment environment: Python 3.10 venv + patched ABIDES.
# Requires: uv (https://docs.astral.sh/uv/) and git.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ABIDES_DIR="$ROOT/third_party/abides-jpmc-public"
ABIDES_URL="https://github.com/jpmorganchase/abides-jpmc-public.git"
ABIDES_COMMIT="$(cat "$ROOT/patches/abides_commit.txt")"

cd "$ROOT"
uv python install 3.10
[ -d .venv ] || uv venv --python 3.10 .venv

if [ ! -d "$ABIDES_DIR" ]; then
  git clone "$ABIDES_URL" "$ABIDES_DIR"
  git -C "$ABIDES_DIR" checkout "$ABIDES_COMMIT"
  git -C "$ABIDES_DIR" apply "$ROOT/patches/abides_py310_arm64.patch"
fi

uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps \
  -e "$ABIDES_DIR/abides-core" -e "$ABIDES_DIR/abides-markets" -e "$ABIDES_DIR/abides-gym"
uv pip install --python .venv/bin/python --no-deps -e .   # this project's package (src/execrl)

.venv/bin/python -W ignore -c "import abides_core, abides_markets, abides_gym, execrl, stable_baselines3; print('environment ready')"
