TASK=LaMP_5_time
output_dir=../checkpoint/checkpoint-lamp5
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'


if [ ! -d "$output_dir" ]; then
    mkdir -p "$output_dir"
    echo "Directory $output_dir did not exist; created it."
elif [ "$(ls -A $output_dir)" ]; then
    echo "Directory $output_dir is not empty; deleting files..."
    rm -rf "$output_dir"/*
    echo "All files in the directory have been deleted."
fi

CUDA_VISIBLE_DEVICES=0,3 \
NPROC_PER_NODE=2 \
MASTER_PORT=29505 \
swift sft \
    --model /data/opensource_model/Qwen3-8B/ \
    --train_type lora \
    --template qwen3_nothinking \
    --dataset ../${TASK}/formatted/train_sft.jsonl \
    --gradient_checkpointing true \
    --add_version false \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 1 \
    --lr_scheduler_type cosine \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --target_modules all-linear \
    --gradient_accumulation_steps 8 \
    --eval_steps 30 \
    --save_steps 30 \
    --save_total_limit 100 \
    --logging_steps 20 \
    --max_length 3076 \
    --output_dir $output_dir \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 150 \
    --seed 42


