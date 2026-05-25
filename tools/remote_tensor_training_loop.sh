#!/usr/bin/env bash
set -euo pipefail

TORCH_ROOT="${TORCH_ROOT:-/home/aesop/orbit-wars-torch}"
MAIN_ROOT="${MAIN_ROOT:-/home/aesop/orbit-wars}"
START_ITERATION="${START_ITERATION:-23}"
DURATION_MINUTES="${DURATION_MINUTES:-20}"
NUM_ENVS="${NUM_ENVS:-128}"
EPOCHS="${EPOCHS:-5}"
MAX_ROWS="${MAX_ROWS:-5000000}"
TARGETS_PER_SOURCE="${TARGETS_PER_SOURCE:-8}"
EPISODE_STEPS="${EPISODE_STEPS:-500}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-40}"
ACTIVE_MODEL="${ACTIVE_MODEL:-$TORCH_ROOT/models/tensor_loop_active.pt}"
BASELINE_MODEL="${BASELINE_MODEL:-$TORCH_ROOT/models/torch_resnet_iter_21_last.pt}"

mkdir -p "$TORCH_ROOT/logs" "$TORCH_ROOT/models"
if [[ ! -f "$ACTIVE_MODEL" ]]; then
  cp "$BASELINE_MODEL" "$ACTIVE_MODEL"
fi

iter="$START_ITERATION"
while true; do
  run_name="$(printf 'tensor_remote_loop_iter_%03d' "$iter")"
  iter_dir="$TORCH_ROOT/data/processed/$run_name"
  inc_dir="$iter_dir/incremental_games"
  prepared_dir="$iter_dir/model_training_dataset_parts"
  log_dir="$TORCH_ROOT/logs/$run_name"
  model_base="$TORCH_ROOT/models/torch_resnet_tensor_remote_loop_iter_$(printf '%03d' "$iter").pt"
  mkdir -p "$inc_dir" "$prepared_dir" "$log_dir"

  echo "{\"event\":\"iteration_started\",\"iteration\":$iter,\"run_name\":\"$run_name\"}" | tee -a "$TORCH_ROOT/logs/remote_tensor_training_loop.events.jsonl"

  cd "$TORCH_ROOT"
  .venv/bin/python3 tools/tensor_generate_training_data.py \
    --checkpoint "$ACTIVE_MODEL" \
    --output-dir "$inc_dir" \
    --num-envs "$NUM_ENVS" \
    --duration-minutes "$DURATION_MINUTES" \
    --episode-steps "$EPISODE_STEPS" \
    --rollout-steps "$ROLLOUT_STEPS" \
    --targets-per-source "$TARGETS_PER_SOURCE" \
    --device cuda \
    --role remote \
    --seed "$((900000 + iter * 10000))" \
    --log-every-seconds 60 \
    > "$log_dir/generate.log" 2>&1

  cd "$MAIN_ROOT"
  .venv/bin/python3 scripts/prepare_training_dataset.py \
    --input-dir "$inc_dir" \
    --output-dir "$prepared_dir" \
    > "$log_dir/prepare.log" 2>&1

  .venv/bin/python3 scripts/train_resnet_model.py \
    --dataset-path "$prepared_dir" \
    --model-path "$model_base" \
    --max-rows "$MAX_ROWS" \
    --epochs "$EPOCHS" \
    > "$log_dir/train.log" 2>&1

  promoted="${model_base%.pt}_last.pt"
  if [[ ! -f "$promoted" ]]; then
    promoted="$model_base"
  fi
  cp "$ACTIVE_MODEL" "${ACTIVE_MODEL%.pt}_backup_iter_${iter}_$(date +%s).pt"
  cp "$promoted" "$ACTIVE_MODEL"
  echo "{\"event\":\"promoted\",\"iteration\":$iter,\"model\":\"$promoted\",\"active\":\"$ACTIVE_MODEL\"}" | tee -a "$TORCH_ROOT/logs/remote_tensor_training_loop.events.jsonl"
  iter="$((iter + 1))"
done
