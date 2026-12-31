#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
shopt -s nullglob dotglob
workflows=(.github/workflows/*.{yml,yaml})
if (( ${#workflows[@]} )); then
    echo "Hosted workflow detected" >&2
    exit 1
fi
tracked=$(git ls-files)
if grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|target/.*|__pycache__/.*|.*\.(log|dta)|.*\.DONE|\.github/workflows/.*\.ya?ml)$' <<<"$tracked"; then
    echo "Forbidden tracked file" >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export CFLAGS="-O3 -mcpu=native -ffp-contract=off -pthread"
if [[ "$(uname -m)" == x86_64 ]]; then
    export CFLAGS="-O3 -march=native -ffp-contract=off -pthread"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang $CFLAGS benchmarks/reference.c -o target/reference -lm
python_bin=/tmp/sota-venv/bin/python
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
"$python_bin" benchmarks/check.py "$@"
"$python_bin" benchmarks/tables.py "$@"
