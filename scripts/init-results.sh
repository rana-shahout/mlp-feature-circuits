#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
pool_results="$HOME/orcd/pool/mlp-feature-circuits/results"
repo_results="$repo_root/results"

if [[ -L "$repo_results" ]]; then
    if [[ "$(realpath -m -- "$repo_results")" != "$(realpath -m -- "$pool_results")" ]]; then
        echo "Existing results symlink points elsewhere: $repo_results" >&2
        exit 1
    fi
elif [[ -e "$repo_results" ]]; then
    echo "Existing results path needs manual review: $repo_results" >&2
    exit 1
fi

mkdir -p -- "$pool_results"
if [[ ! -L "$repo_results" ]]; then
    ln -sT -- "$pool_results" "$repo_results"
fi

index="$pool_results/INDEX.md"
if [[ ! -e "$index" && ! -L "$index" ]]; then
    (set -o noclobber; cat > "$index" <<'EOF'
# Experiment results

| Research direction | Experiment | Run ID | Status | Key findings | Summary | Figures |
| --- | --- | --- | --- | --- | --- | --- |

Add a row when a run is registered and update it as evidence becomes available.
Summary and figure links are relative to this index. Use an em dash for pending
artifacts. The latest link becomes available after the first completed run
passes review.
EOF
    )
fi
test -f "$index"
printf 'Open %s/INDEX.md in VS Code Markdown Preview.\n' "$repo_results"
