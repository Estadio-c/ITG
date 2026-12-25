"""
LaMP two-stage (identify -> generate) inference script
Two-Stage Cluster-Selection Inference with VLLM for LaMP Tasks

Input format (from formatted/train_rl.jsonl or formatted/dev.jsonl):
{
    "messages": [{"role": "system", ...}, {"role": "user", ...}],
    "source_clusters": {"0": "formatted profiles...", "1": "...", ...},
    "stage2_prompt_template": "...{selected_clusters_info}...",  # produced for both train_rl and dev by prepare_two_stage.py
    "ground_truth_output": "the actual answer",
    "user_id": ..., "task": "LaMP_4_time"
}

Output format (compatible with evaluate_results.py):
{"ground_truth": "...", "generated": "...", "stage1_output": "...", "selected_cluster": "0"}
"""

import vllm
from transformers import AutoTokenizer
import json
from tqdm import tqdm
import argparse
import re
from vllm.lora.request import LoRARequest

SAMPLING_SEED = 608  # fixed vLLM sampling seed for reproducible inference
VLLM_TENSOR_PARALLEL_SIZE = 1
VLLM_GPU_MEMORY_UTILIZATION = 0.8



def extract_cluster_id(text: str):
    """Parse <source>cluster_id</source> from model output; return the unit ID string or None"""
    match = re.search(r'<source>(.*?)</source>', text, re.DOTALL)
    if not match:
        return None
    raw = match.group(1).strip()
    if raw.isdigit():
        return raw
    num_match = re.search(r'(\d+)', raw)
    if num_match:
        return num_match.group(1)
    return raw


def build_stage2_prompt(selected_id: str, item: dict) -> str:
    """
    Build the stage2 prompt:
      replace {selected_clusters_info} in stage2_prompt_template with the selected unit content.
      If no valid unit was selected, fall back to concatenating all non-empty units.
    """
    source_clusters = item.get('source_clusters', {})
    template = item.get('stage2_prompt_template', '')

    if selected_id is not None and selected_id in source_clusters:
        cluster_content = source_clusters[selected_id]
    else:
        cluster_content = "\n".join(v for v in source_clusters.values() if v) if source_clusters else "None"

    return template.replace('{selected_clusters_info}', cluster_content)


def two_stage_generate(model_name, data_path, batch, max_new_tokens, save_name, lora_path):
    """LaMP two-stage inference: Stage 1 identification -> Stage 2 final generation"""
    data = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))

    print(f'Samples: {len(data)}')
    all_len = len(data)
    num = int(all_len / batch)

    use_lora = lora_path and lora_path.strip() and lora_path.strip().lower() != "none"
    print(f'Use LoRA: {use_lora}')
    if use_lora:
        print(f'LoRA path: {lora_path}')

    llm = vllm.LLM(
        model_name,
        tensor_parallel_size=VLLM_TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        trust_remote_code=True,
        dtype="bfloat16",
        enforce_eager=True,
        enable_lora=use_lora
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # Stage 1: identification sampling params
    sampling_params_s1 = vllm.SamplingParams(
        top_k=50,
        top_p=0.9,
        temperature=0.7,
        max_tokens=max_new_tokens,
        seed=SAMPLING_SEED
    )
    # Stage 2: generation sampling params
    sampling_params_s2 = vllm.SamplingParams(
        top_k=50,
        top_p=0.7,
        temperature=0.4,
        max_tokens=max_new_tokens,
        seed=SAMPLING_SEED
    )

    with open(save_name, 'w', encoding='utf-8') as f:
        pass

    for i in tqdm(range(num + 1), desc="Inference"):
        start_idx = i * batch
        end_idx = min((i + 1) * batch, all_len)
        if start_idx >= all_len:
            break

        batch_data = data[start_idx:end_idx]

        # ── Stage 1: identification ──────────────────────────────────────
        stage1_messages = [
            [item['messages'][0], item['messages'][1]] for item in batch_data
        ]
        stage1_inputs = tokenizer.apply_chat_template(
            stage1_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        if use_lora:
            stage1_responses = llm.generate(
                prompts=stage1_inputs,
                use_tqdm=False,
                sampling_params=sampling_params_s1,
                lora_request=LoRARequest("adapter", 1, lora_path)
            )
        else:
            stage1_responses = llm.generate(
                prompts=stage1_inputs,
                use_tqdm=False,
                sampling_params=sampling_params_s1
            )
        stage1_outputs = [r.outputs[0].text for r in stage1_responses]

        # ── Stage 2: generate the final answer from the selected unit ──────
        stage2_messages = []
        selected_ids = []
        for local_idx, (item, s1_out) in enumerate(zip(batch_data, stage1_outputs)):
            selected_id = extract_cluster_id(s1_out)
            selected_ids.append(selected_id)
            if selected_id is None:
                sample_idx = start_idx + local_idx
                debug_output = s1_out.replace('\n', '\\n').replace('\r', '\\r')
                max_debug_len = 500
                if len(debug_output) > max_debug_len:
                    debug_output = debug_output[:max_debug_len] + '...(truncated)'
                print(f"  ⚠️  Warning: could not parse a unit ID from the stage1 output, using fallback. sample={sample_idx}")
                print(f"     stage1_output={debug_output}")
            stage2_prompt = build_stage2_prompt(selected_id, item)
            stage2_messages.append([
                item['messages'][0],
                item['messages'][1],
                {"role": "assistant", "content": s1_out},
                {"role": "user", "content": stage2_prompt},
            ])

        stage2_inputs = tokenizer.apply_chat_template(
            stage2_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        if use_lora:
            stage2_responses = llm.generate(
                prompts=stage2_inputs,
                use_tqdm=False,
                sampling_params=sampling_params_s2,
                lora_request=LoRARequest("adapter", 1, lora_path)
            )
        else:
            stage2_responses = llm.generate(
                prompts=stage2_inputs,
                use_tqdm=False,
                sampling_params=sampling_params_s2
            )
        stage2_outputs = [r.outputs[0].text for r in stage2_responses]

        # ── Save results ({ground_truth, generated}, compatible with evaluate_results.py) ─
        with open(save_name, 'a', encoding='utf-8') as f:
            for item, s1_out, s2_out, sel_id in zip(batch_data, stage1_outputs, stage2_outputs, selected_ids):
                result = {
                    'ground_truth': item.get('ground_truth_output', ''),
                    'generated': s2_out,
                    'stage1_output': s1_out,
                    'selected_cluster': sel_id,
                }
                f.write(json.dumps(result, ensure_ascii=False) + '\n')

    print(f'\nInference done! Results saved to: {save_name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LaMP two-stage inference')
    parser.add_argument('--batch', type=int, default=32, help='Batch size')
    parser.add_argument('--max_len', type=int, default=512, help='Max generation length')
    parser.add_argument('--model_name', type=str, required=True, help='Base model path')
    parser.add_argument('--save_name', type=str, required=True, help='Output file path')
    parser.add_argument('--test_file', type=str, required=True, help='Test data path')
    parser.add_argument('--lora_path', type=str, default="", help='LoRA adapter path (optional)')
    args = parser.parse_args()

    two_stage_generate(
        args.model_name,
        args.test_file,
        args.batch,
        args.max_len,
        args.save_name,
        args.lora_path
    )