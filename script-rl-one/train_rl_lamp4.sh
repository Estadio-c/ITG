TASK=LaMP_4_time
LAMP_NUM=lamp4
SFT_CHECKPOINT=checkpoint-270      # fixed: RL Stage I always starts from this SFT checkpoint
output_dir=../checkpoint-rl1-phase1/checkpoint-${LAMP_NUM}

if [ ! -d "$output_dir" ]; then
    mkdir -p "$output_dir"
    echo "Directory $output_dir did not exist; created it."
elif [ "$(ls -A $output_dir)" ]; then
    echo "Directory $output_dir is not empty; deleting files..."
    rm -rf "$output_dir"/*
    echo "All files in the directory have been deleted."
fi

export WANDB_MODE=disabled
export WANDB_DISABLED=true
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
# export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

CUDA_VISIBLE_DEVICES=0,6 \
NPROC_PER_NODE=2 \
swift rlhf \
    --rlhf_type grpo \
    --model /data/opensource_model/Qwen3-8B/ \
    --template qwen3_nothinking \
    --response_prefix '<think>\n\n</think>\n\n' \
    --adapters ../checkpoint/checkpoint-${LAMP_NUM}/${SFT_CHECKPOINT} \
    --ref_adapters ../checkpoint/checkpoint-${LAMP_NUM}/${SFT_CHECKPOINT} \
    --train_type lora \
    --add_version false \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.6 \
    --vllm_max_model_len 3076 \
    --vllm_tensor_parallel_size 1 \
    --dataset ../${TASK}/formatted/train_rl.jsonl \
    --load_from_cache_file true \
    --external_plugins ../plugin/two_stage_grpo.py \
    --multi_turn_scheduler lamp_cluster \
    --max_turns 1 \
    --reward_funcs lamp_cluster_selection \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --max_length 1500 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --eval_steps 60 \
    --save_steps 60 \
    --learning_rate 1e-6 \
    --beta 0 \
    --save_total_limit 100 \
    --logging_steps 10 \
    --output_dir $output_dir \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --max_completion_length 256 \
    --num_generations 8 \
    --temperature 1.5 \
    --top_p 0.9 \
    --top_k 50 \
    --deepspeed zero2 \
    --sleep_level 0 \
    --offload_optimizer True \
    --offload_model True \
    --log_completions true \
    --async_generate false 

