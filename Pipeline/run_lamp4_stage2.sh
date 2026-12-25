#!/bin/bash
set -e

# Project root (parent of this Pipeline/ directory)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "========== LaMP4 stage-2 pipeline =========="
echo "Start time: $(date)"
echo ""

# Auto-select GPUs: pick two GPUs among 0-6 with >43 GB free memory
while true; do
    GPUS=()
    for i in $(seq 0 6); do
        free=$(($(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $i | tr -d ' ') / 1024))
        [ $free -gt 43 ] && GPUS+=($i)
        [ ${#GPUS[@]} -ge 2 ] && break
    done
    [ ${#GPUS[@]} -ge 2 ] && break
    sleep 5
done
TRAIN_CUDA="${GPUS[0]},${GPUS[1]}"
INFER_CUDA="${GPUS[0]}"
echo "Training GPU: $TRAIN_CUDA | Inference GPU: $INFER_CUDA"

# Rewrite CUDA_VISIBLE_DEVICES in the sub-scripts with sed
sed -i "s/^CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=${TRAIN_CUDA} \\\\/" ${ROOT}/script-rl-two/lamp4/train_rl_lamp4.sh
sed -i "s/^CUDA_DEVICE=.*/CUDA_DEVICE=${INFER_CUDA}/" ${ROOT}/infer-two/lamp4/lamp4-infer-two_stage.sh

echo ">>> [Step 1/2] RL Phase2 training"
cd ${ROOT}/script-rl-two/lamp4
bash train_rl_lamp4.sh
echo ">>> RL Phase2 training finished"
echo ""

echo ">>> [Step 2/2] RL Phase2 checkpoint inference"
cd ${ROOT}/infer-two/lamp4
bash lamp4-infer-two_stage.sh
echo ">>> RL Phase2 inference finished"
echo ""

echo "========== All done =========="
echo "End time: $(date)"

