#!/bin/bash
set -e

# Project root (parent of this Pipeline/ directory)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "========== LaMP4 full pipeline =========="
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
sed -i "s/^CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=${TRAIN_CUDA} \\\\/" ${ROOT}/script-sft/tran_sft_lamp4.sh
sed -i "s/^CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=${TRAIN_CUDA} \\\\/" ${ROOT}/script-rl-one/train_rl_lamp4.sh
sed -i "s/^CUDA_DEVICE=.*/CUDA_DEVICE=${INFER_CUDA}/" ${ROOT}/infer-two/lamp4/lamp4-infer-sft.sh
sed -i "s/^CUDA_DEVICE=.*/CUDA_DEVICE=${INFER_CUDA}/" ${ROOT}/infer-two/lamp4/lamp4-infer-one-stage.sh

echo ">>> [Step 1/4] SFT training"
cd ${ROOT}/script-sft
bash tran_sft_lamp4.sh
echo ">>> SFT training finished"
echo ""

echo ">>> [Step 2/4] RL training"
cd ${ROOT}/script-rl-one
bash train_rl_lamp4.sh
echo ">>> RL training finished"
echo ""

echo ">>> [Step 3/4] SFT checkpoint inference"
cd ${ROOT}/infer-two/lamp4
bash lamp4-infer-sft.sh
echo ">>> SFT inference finished"
echo ""

echo ">>> [Step 4/4] RL checkpoint inference"
cd ${ROOT}/infer-two/lamp4
bash lamp4-infer-one-stage.sh
echo ">>> RL inference finished"
echo ""

echo "========== All done =========="
echo "End time: $(date)"
