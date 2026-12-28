#!/usr/bin/env bash
# Source this file from an evaluation launcher, then call benchmark_path DATASET.
BENCHMARK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_SPLIT="${BENCHMARK_SPLIT:-expanded}"

case "$BENCHMARK_SPLIT" in
  expanded|toolstar|dev|full) BENCHMARK_LABEL="$BENCHMARK_SPLIT" ;;
  *) echo "BENCHMARK_SPLIT must be expanded, toolstar, dev or full" >&2; return 2 ;;
esac

benchmark_path() {
  local dataset="$1" folder=dev
  case "$dataset" in
    hotpotqa|2wiki|musique)
      if [[ "$BENCHMARK_SPLIT" == expanded ]]; then
        folder=expanded
      fi
      ;;
    nq|triviaqa|popqa|bamboogle) ;;  # Shared by Expanded and Tool-Star.
    *) echo "Unknown benchmark dataset: $dataset" >&2; return 2 ;;
  esac
  if [[ "$BENCHMARK_SPLIT" == full ]]; then
    folder=full
  fi
  local file="$BENCHMARK_DIR/$folder/$dataset.jsonl"
  if [[ ! -s "$file" ]]; then
    echo "Missing or empty benchmark file: $file" >&2
    return 2
  fi
  printf '%s\n' "$file"
}
