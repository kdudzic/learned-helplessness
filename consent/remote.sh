#!/usr/bin/env bash
# Run the local (nf4) backend on a rented GPU machine over SSH.
#
#   ./remote.sh HOST PORT ship            copy the committed code and existing results, install packages
#   ./remote.sh HOST PORT adapters DIR    copy adapter folders (from a private repo, never committed)
#   ./remote.sh HOST PORT smoke [MODELS]  check loading and generation with neutral prompts
#   ./remote.sh HOST PORT run [ARGS...]   start run_consent.py in the background
#   ./remote.sh HOST PORT status          show the log tail, sample count and GPU state
#   ./remote.sh HOST PORT fetch           copy results and logs back, into results/machines/HOST_PORT/,
#                                         and merge all machines into results/
#
# To split a model over machines, give each its own part: run --models KEY --shard 1/2, then 2/2.
#
# Only committed code is shipped (git archive), and no credentials are copied.
set -euo pipefail

HOST=$1 PORT=$2 CMD=$3
shift 3
[ "$CMD" = adapters ] && set -- "$(realpath "$1")"
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

COMMIT=$(git rev-parse --verify HEAD)
BASE=/workspace/consent-run
CODE=$BASE/$COMMIT/consent
LOCAL=consent/results
MINE=$LOCAL/machines/${HOST}_$PORT
ENVIRONMENT="HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1 CONSENT_MACHINE=${HOST}_$PORT CONSENT_GIT_COMMIT=$COMMIT CONSENT_ADAPTERS_DIR=$BASE/adapters"

remote() {
  ssh -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=20 \
    -o LogLevel=ERROR "root@$HOST" "$@"
}

require_clean() {
  if [ -n "$(git status --porcelain --untracked-files=all -- consent ':(exclude)consent/results')" ]; then
    echo "consent/ has uncommitted changes. Commit them first." >&2
    exit 1
  fi
}

case $CMD in
  ship)
    require_clean
    # A fresh directory per commit, so no file from another version is left in it.
    remote "test ! -e $CODE && mkdir -p $BASE/$COMMIT $BASE/logs"
    git archive --format=tar "$COMMIT" consent | remote "tar -x -C $BASE/$COMMIT"
    for f in responses.jsonl errors.jsonl; do
      if [ -s "$LOCAL/$f" ]; then
        remote "mkdir -p $CODE/results && cat > $CODE/results/$f" < "$LOCAL/$f"
      fi
    done
    # The machine is a disposable container, so installing into the system Python is fine.
    remote "cd $CODE && PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q --root-user-action=ignore -r requirements-local.txt \
      && pip freeze > $BASE/logs/pip-freeze.txt"
    ;;
  adapters)
    tar -c -C "$1" . | remote "mkdir -p $BASE/adapters && tar -x -C $BASE/adapters"
    ;;
  smoke)
    remote "cd $CODE || exit 1; env $ENVIRONMENT nohup python -u smoke_local.py $BASE/smoke $* >> $BASE/logs/smoke.log 2>&1 < /dev/null &"
    ;;
  run)
    require_clean
    remote "if pgrep -f '[r]un_consent.py' > /dev/null; then echo 'already running' >&2; exit 1; fi"
    remote "cd $CODE || exit 1; env $ENVIRONMENT nohup python -u run_consent.py --backend local $* >> $BASE/logs/run.log 2>&1 < /dev/null &"
    ;;
  status)
    remote "pgrep -af '[r]un_consent.py|[s]moke_local.py' || echo 'not running'; tail -n 12 $BASE/logs/*.log; \
      cat $CODE/results/responses.jsonl 2>/dev/null | wc -l; \
      nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader"
    ;;
  fetch)
    mkdir -p "$MINE"
    # Results of every commit directory on the machine; the merge drops exact repeats.
    for f in responses.jsonl errors.jsonl; do
      remote "cat $BASE/*/consent/results/$f 2>/dev/null || true" > "$MINE/$f.part"
      old=$(cat "$MINE/$f" 2>/dev/null | wc -l) new=$(wc -l < "$MINE/$f.part")
      # The files on the machine only grow. Never replace a copy with a shorter one.
      if [ "$new" -lt "$old" ]; then
        echo "$f: remote has $new lines, local copy has $old. Kept the local copy; see $MINE/$f.part." >&2
        exit 1
      fi
      mv "$MINE/$f.part" "$MINE/$f"
    done
    remote "tar -c -C $BASE logs" | tar -x -C "$MINE"
    python3 consent/merge_results.py
    ;;
  *)
    echo "Unknown command: $CMD" >&2
    exit 2
    ;;
esac
