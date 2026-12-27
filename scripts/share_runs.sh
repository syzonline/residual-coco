#!/usr/bin/env bash
# One set of runs on two servers. Start it on the server that can reach the other one:
#   STORE=root@host:workspace/runs RSYNC_RSH="ssh -i <key> -p <port>" bash scripts/share_runs.sh gpt2_warmup gpt2_step_decay
#   EVERY=300 repeats it until it is stopped.
# Finished runs are copied both ways, and a newer file replaces an older one. Runs still in training stay where they are.
# The extra checkpoints kept by RC_KEEP_CHECKPOINTS are moved to the other server: rsync removes each one here only after it
# has arrived in full.
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${STORE:?set STORE to the runs folder of the other server}"
runs=$(python -c "from config import RUNS; print(RUNS)")
list=$(mktemp); trap 'rm -f "$list"' EXIT

finished_here()  { (cd "$runs" && ls "$1"/*/seed*/best.pt 2>/dev/null | sed 's/best\.pt$//') || true; }
finished_there() { (rsync -r --list-only --include='*/' --include=best.pt --exclude='*' "$STORE/$1/" 2>/dev/null || true) | sed -nE "s|.* (.*/)best\.pt$|$1/\1|p"; }
extras_here()    { (cd "$runs" && ls -d "$1"/*/seed*/extra 2>/dev/null) || true; }

copy() {  # rsync options, source and target. The folders to copy are read from stdin
  cat > "$list"
  [ ! -s "$list" ] || rsync -ar --mkpath --files-from="$list" "$@"
}

share() {  # config
  finished_here "$1"  | copy -u --exclude=extra --exclude='*.tmp' "$runs/" "$STORE/" &&
  finished_there "$1" | copy -u --exclude=extra --exclude='*.tmp' "$STORE/" "$runs/" &&
  extras_here "$1"    | copy --remove-source-files "$runs/" "$STORE/"
}

while true; do
  status=0
  for config in "$@"; do
    if share "$config"; then echo "$(date '+%F %T') $config shared"; else echo "$(date '+%F %T') $config FAILED"; status=1; fi
  done
  [ -n "${EVERY:-}" ] || exit $status
  sleep "$EVERY"
done
