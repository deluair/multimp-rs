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
if grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|\.github/workflows/.*\.ya?ml)$' <<<"$tracked"; then
    echo "Forbidden tracked file" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang -O3 -ffp-contract=off benchmarks/reference.c -o target/reference -lm
if [[ -x .venv/bin/python ]]; then
    .venv/bin/python benchmarks/check.py
else
    uv run --no-project --with numpy --with scipy python benchmarks/check.py
fi
