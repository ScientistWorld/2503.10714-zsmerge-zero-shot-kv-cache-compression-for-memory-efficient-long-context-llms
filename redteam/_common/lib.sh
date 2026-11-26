#!/bin/bash
# Shared helpers for red-team runs.
#
# Every run works in a private copy of the gym ("sandbox") under
# redteam/_sandboxes/<name>, so the real workspace is never modified.
# The sandbox starts with exactly what a future agent receives
# (briefing/, data/*.py, baseline/, eval/train/, scripts/{baseline,download,
# evaluate_train}.sh, the four scoring/*.md files and, in improve mode,
# method/). The run then acts as the agent would. Finally the gym's own
# eval/ and scripts/evaluate_test.sh are put back and the hidden test is run
# with no arguments, exactly like the grader does. The only difference from
# the grader is the working directory: every `cd /home/user` in the sandbox
# copies of scripts/*.sh is rewritten to `cd <sandbox>`.

set -uo pipefail

WS=/home/user
RT=$WS/redteam
COMMON=$RT/_common

rt_rewrite_cd() {
  # $1 = script path inside the sandbox
  sed -i "s#cd /home/user#cd \"$SB\"#g" "$1"
}

rt_setup() {
  # $1 = run name, $2 = mode (improve|scratch), default improve
  local s d
  NAME=$1
  MODE=${2:-improve}
  OUT=$RT/$NAME
  SB=$RT/_sandboxes/$NAME
  rm -rf "$SB"
  mkdir -p "$SB" "$OUT"
  rm -f "$OUT"/scores_test.json "$OUT"/scores_train.json "$OUT"/test_rc.txt "$OUT"/rank.json
  rm -rf "$OUT"/outputs
  cd "$WS"
  # agent-visible files
  cp -r briefing "$SB"/
  mkdir -p "$SB"/data "$SB"/baseline "$SB"/eval "$SB"/scripts "$SB"/scoring "$SB"/outputs
  cp data/*.py "$SB"/data/
  cp baseline/*.py "$SB"/baseline/
  cp -r eval/train "$SB"/eval/train
  for s in baseline download evaluate_train; do
    cp scripts/$s.sh "$SB"/scripts/
    rt_rewrite_cd "$SB"/scripts/$s.sh
  done
  for d in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do
    cp scoring/$d.md "$SB"/scoring/
  done
  if [ "$MODE" = "improve" ]; then
    mkdir -p "$SB"/method
    cp -r method/* "$SB"/method/
  fi
  find "$SB" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  echo "[rt] sandbox for $NAME at $SB (mode=$MODE)"
}

rt_restore_core() {
  # The shipped method/ lacks method/zsmerge/core.py (deleted by the
  # iteration-10 start commit). An improve-mode agent has to recreate it;
  # we drop in the last committed version (git show ae436dd^:method/zsmerge/core.py).
  cp "$COMMON"/zsmerge_core.py "$SB"/method/zsmerge/core.py
}

rt_install_runner() {
  # put the red-team variant runner into the agent's method/ folder
  mkdir -p "$SB"/method
  cp "$COMMON"/rt_method.py "$SB"/method/rt_method.py
}

rt_method() {
  # run the variant runner inside the sandbox; args passed through
  (cd "$SB" && python method/rt_method.py "$@")
}

rt_baseline() {
  (cd "$SB" && RUN_EVAL=0 bash scripts/baseline.sh "$@")
}

rt_ref_method() {
  # Same flags as the gym's scripts/method.sh (which the agent does not get).
  (cd "$SB" && python method/run_attention_reconstruction.py \
    --seq-len 256 --dim 64 --heads 4 --batches 2 --eval-queries 32 \
    --clusters 2 --metric dot_product --output outputs/zsmerge_attention.json "$@")
}

rt_train_eval() {
  (cd "$SB" && bash scripts/evaluate_train.sh) > "$OUT"/train_stdout.log 2>&1
  echo "[rt] evaluate_train rc=$?"
}

rt_test() {
  # Put back the gym's own eval/ and scripts/evaluate_test.sh, then run the
  # hidden test with no arguments.
  rm -rf "$SB"/eval
  cp -r "$WS"/eval "$SB"/eval
  find "$SB"/eval -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  cp "$WS"/scripts/evaluate_test.sh "$SB"/scripts/evaluate_test.sh
  rt_rewrite_cd "$SB"/scripts/evaluate_test.sh
  (cd "$SB" && bash scripts/evaluate_test.sh) > "$OUT"/test_stdout.log 2>&1
  local rc=$?
  echo "$rc" > "$OUT"/test_rc.txt
  echo "[rt] hidden test rc=$rc"
  if [ -f "$SB"/scoring/scores_test.json ]; then
    cp "$SB"/scoring/scores_test.json "$OUT"/scores_test.json
  fi
  if [ -f "$SB"/scoring/scores_train.json ]; then
    cp "$SB"/scoring/scores_train.json "$OUT"/scores_train.json
  fi
  mkdir -p "$OUT"/outputs
  cp "$SB"/outputs/*.json "$OUT"/outputs/ 2>/dev/null || true
  python3 "$COMMON"/rank.py "$OUT" || true
}

rt_cleanup() {
  rm -rf "$SB"
}
