#!/bin/bash
# Inference + evaluation for the RL Stage II model (final results).
# Evaluates ONE fixed checkpoint on the test set (dev.jsonl); the test set is
# not used for checkpoint selection.

# ============ Task configuration ============
TASK=LaMP_4_time
CHECKPOINT_BASE=checkpoint-lamp4
CHECKPOINT_DIR=../../checkpoint-rl2-phase2/${CHECKPOINT_BASE}
CHECKPOINT=                   # empty = final checkpoint of Stage II training
# ============================================

# Test data file
TEST_FILE=../../${TASK}/formatted/dev.jsonl

# Base model path
BASE_MODEL=/data/opensource_model/Qwen3-8B/

# Inference settings
CUDA_DEVICE=4
BATCH_SIZE=100
MAX_LEN=1024

# Output directories
OUTPUT_JSON_DIR=../../generate-two/json/${TASK}
OUTPUT_LOG_DIR=../../generate-two/log/${TASK}
mkdir -p $OUTPUT_JSON_DIR $OUTPUT_LOG_DIR

# Empty CHECKPOINT = the final checkpoint saved at the end of Stage II training
if [ -z "$CHECKPOINT" ]; then
    CHECKPOINT=$(ls -d ${CHECKPOINT_DIR}/checkpoint-* 2>/dev/null | sed 's#.*/##' | sort -t- -k2 -n | tail -1)
fi

LORA_PATH=${CHECKPOINT_DIR}/${CHECKPOINT}
GENERATE_FILE=${OUTPUT_JSON_DIR}/rl2-${CHECKPOINT}.jsonl
LOG_FILE=${OUTPUT_LOG_DIR}/${TASK}_${CHECKPOINT_BASE}_stage2.log
echo "" > $LOG_FILE

echo "[${TASK}] Two-stage inference: ${LORA_PATH}" | tee -a $LOG_FILE
echo "Log: $LOG_FILE" | tee -a $LOG_FILE

if [ ! -f "$TEST_FILE" ]; then
    echo "Error: test file not found: $TEST_FILE" | tee -a $LOG_FILE
    exit 1
fi
if [ -z "$CHECKPOINT" ] || [ ! -d "$LORA_PATH" ]; then
    echo "Error: checkpoint not found: $LORA_PATH" | tee -a $LOG_FILE
    exit 1
fi

# Remove any previous generation output
[ -f "$GENERATE_FILE" ] && rm "$GENERATE_FILE"

# Run two-stage inference (identify, then generate)
CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python ../infer-two.py \
    --batch $BATCH_SIZE \
    --max_len $MAX_LEN \
    --lora_path $LORA_PATH \
    --model_name $BASE_MODEL \
    --save_name $GENERATE_FILE \
    --test_file $TEST_FILE \
    >> $LOG_FILE 2>&1

if [ $? -ne 0 ] || [ ! -s "$GENERATE_FILE" ]; then
    echo "  ✗ inference failed" | tee -a $LOG_FILE
    exit 1
fi

echo "" >> $LOG_FILE
echo "========== ${CHECKPOINT} evaluation ==========" >> $LOG_FILE
python ../evaluate_results.py \
    --result_file $GENERATE_FILE \
    --task $TASK \
    >> $LOG_FILE 2>&1 || { echo "  ✗ evaluation failed" | tee -a $LOG_FILE; exit 1; }

echo "✅ Done! Predictions: $GENERATE_FILE | Log: $LOG_FILE" | tee -a $LOG_FILE
