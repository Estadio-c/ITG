#!/bin/bash

# ============================================================
# Data conversion: gain data -> SFT / RL / dev formats
# ============================================================
# Input data (the utility gain of every preference unit is precomputed):
#   - {task}/gain/train_gain.jsonl  one line per query: full profile of each unit + gain of each unit
#   - {task}/gain/dev_units.jsonl   one line per user: unit partition + profile + queries (no gains)
#
# Processing (prepare_two_stage.py):
#   1. train is randomly split into SFT / RL parts according to RL_RATIO
#      - SFT: two-stage dialogue. Turn 1 label = index of the highest-gain unit; Turn 2 = answer generated with that unit
#      - RL:  Stage 1 prompt only, with per-unit gains used as the Stage I RL reward
#   2. dev is expanded into the test format, one line per query
#
# Outputs:
#   - {task}/formatted/train_sft.jsonl
#   - {task}/formatted/train_rl.jsonl
#   - {task}/formatted/dev.jsonl
#   - {task}/formatted/shuffle_map.json   (unit-index shuffle mapping, reused for dev)
# ============================================================

cd "$(dirname "$0")"

# Configuration
RL_RATIO=0.5
SEED=42
SHUFFLE_CLUSTERS=true  # Shuffle unit indices (prevents the model from always picking 0)

# Task list (only these three tasks ship with gain data)
TASKS=(
    "LaMP_4_time"
    "LaMP_5_time"
    "LaMP_7_time"
)

echo "=========================================="
echo "Gain data -> SFT / RL / dev formats"
echo "=========================================="
echo "RL ratio: ${RL_RATIO}, seed: ${SEED}, shuffle unit indices: ${SHUFFLE_CLUSTERS}"
echo ""

total_tasks=${#TASKS[@]}
success_tasks=0
fail_tasks=0

for task in "${TASKS[@]}"; do
    echo "========================================="
    echo "Task: ${task}"
    echo "========================================="

    train_input="${task}/gain/train_gain.jsonl"
    dev_input="${task}/gain/dev_units.jsonl"
    output_dir="${task}/formatted"

    if [ ! -f "${train_input}" ]; then
        echo "  ⚠️ Train file not found: ${train_input}, skipping"
        fail_tasks=$((fail_tasks + 1))
        continue
    fi
    if [ ! -f "${dev_input}" ]; then
        echo "  ⚠️ Dev file not found: ${dev_input}, skipping"
        fail_tasks=$((fail_tasks + 1))
        continue
    fi

    mkdir -p "${output_dir}"

    SHUFFLE_FLAG=""
    if [ "${SHUFFLE_CLUSTERS}" = "true" ]; then
        SHUFFLE_FLAG="--shuffle_clusters"
    fi

    python prepare_two_stage.py \
        --task "${task}" \
        --train_input "${train_input}" \
        --dev_input "${dev_input}" \
        --output_dir "${output_dir}" \
        --rl_ratio ${RL_RATIO} \
        --seed ${SEED} \
        ${SHUFFLE_FLAG}

    if [ $? -eq 0 ]; then
        echo "  ✅ ${task} done"
        success_tasks=$((success_tasks + 1))
    else
        echo "  ❌ ${task} failed"
        fail_tasks=$((fail_tasks + 1))
    fi
    echo ""
done

echo "=========================================="
echo "Succeeded: ${success_tasks} / ${total_tasks}"
echo "Failed: ${fail_tasks} / ${total_tasks}"
echo "=========================================="
