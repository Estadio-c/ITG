"""
Build the datasets for two-stage training (SFT/RL split + formatting).

Stage 1 (identify): the model selects the most useful preference unit (profile cluster) for the query.
Stage 2 (generate): the model generates the response from the full profiles of the selected unit.

Candidate units are combinations (sampled):
  In Stage 1 the model outputs a single unit ID, but each candidate "unit" (each entry of
  `clusters` / `cluster_shapley_values` in the input data) is already a combination of one or
  more elementary preference units. Enumerating every combination of the elementary units is
  intractable, so a subset of combinations is sampled from the full combination space, and each
  sampled combination is scored by its own utility gain. Picking one candidate ID therefore
  means picking a combination of units, so Stage 1 never has to emit multiple IDs.

SFT output format (two-stage dialogue with assistant replies):
{
    "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "[unit summaries + query]"},
        {"role": "assistant", "content": "<source>best_cluster_id</source>"},
        {"role": "user", "content": "[selected unit profiles + instruction + query]"},
        {"role": "assistant", "content": "<result>answer</result>"}
    ]
}

RL output format (Stage 1 prompt only; Stage 2 is assembled at runtime):
{
    "messages": [{"role": "system", ...}, {"role": "user", ...}],
    "source_clusters": {"0": "formatted profiles...", ...},
    "stage2_prompt_template": "...{selected_clusters_info}...",
    "ground_truth_segments_shapley": {"0": 0.45, ...},
    "ground_truth_output": "...",
    "user_id": 10000000,
    "task": "LaMP_4_time"
}

Dev output format (with stage2_prompt_template, without gains):
{
    "messages": [{"role": "system", ...}, {"role": "user", ...}],
    "source_clusters": {"0": "formatted profiles...", ...},
    "stage2_prompt_template": "...{selected_clusters_info}...",
    "ground_truth_output": "...",
    "user_id": 10000000,
    "task": "LaMP_4_time"
}

Input (gains are precomputed):
  - Train: {task}/gain/train_gain.jsonl   (one query per line: content and gain of every unit)
  - Dev:   {task}/gain/dev_units.jsonl    (grouped by user: unit partition, no gains)
Output:
  - {task}/formatted/train_sft.jsonl
  - {task}/formatted/train_rl.jsonl
  - {task}/formatted/dev.jsonl
"""

import json
import argparse
import os
import re
import random
from collections import OrderedDict
from tqdm import tqdm

from convert_all_to_sft import TASK_CONFIG


def shuffle_cluster_ids(clusters_dict, seed_extra=None):
    """
    Randomly shuffle unit IDs and return a new dict (same contents, remapped keys).
    seed_extra gives each sample a different permutation.
    """
    old_keys = sorted(clusters_dict.keys(), key=lambda x: int(x))
    new_keys = old_keys.copy()
    random.shuffle(new_keys)
    mapping = dict(zip(old_keys, new_keys))  # old_id -> new_id
    new_dict = {mapping[k]: v for k, v in clusters_dict.items()}
    return new_dict, mapping


# ============================================================================
# Per-task unit summary functions (Stage 1 shows a short summary of each unit's theme)
# ============================================================================

def cluster_summary_lamp1(profiles):
    """LaMP_1: show paper titles"""
    return "; ".join(p.get('title', '')[:100] for p in profiles)


def cluster_summary_lamp2(profiles):
    """LaMP_2: show tags and description snippets"""
    items = []
    for p in profiles:
        tag = p.get('tag', '')
        desc = p.get('description', '')[:80]
        items.append(f"[{tag}] {desc}")
    return "; ".join(items)


def cluster_summary_lamp3(profiles):
    """LaMP_3: show scores and text snippets"""
    items = []
    for p in profiles:
        score = p.get('rate', p.get('score', '?'))
        text = p.get('text', '')[:60]
        items.append(f"(score={score}) {text}")
    return "; ".join(items)


def cluster_summary_lamp4(profiles):
    """LaMP_4: show article titles"""
    return "; ".join(p.get('title', '')[:100] for p in profiles)


def cluster_summary_lamp5(profiles):
    """LaMP_5: show paper titles"""
    return "; ".join(p.get('title', '')[:100] for p in profiles)


def cluster_summary_lamp7(profiles):
    """LaMP_7: show tweet snippets"""
    return "; ".join(p.get('text', '')[:80] for p in profiles)


CLUSTER_SUMMARY_FN = {
    "LaMP_1_time": cluster_summary_lamp1,
    "LaMP_2_time": cluster_summary_lamp2,
    "LaMP_3_time": cluster_summary_lamp3,
    "LaMP_4_time": cluster_summary_lamp4,
    "LaMP_5_time": cluster_summary_lamp5,
    "LaMP_7_time": cluster_summary_lamp7,
}


# ============================================================================
# Stage 1 system prompts (task-specific unit identification instructions)
# ============================================================================

STAGE1_SYSTEM_PROMPTS = {
    "LaMP_1_time": (
        "You are a helpful assistant for personalized citation identification. "
        "Your task is to select the most relevant profile cluster(s) for the given query."
    ),
    "LaMP_2_time": (
        "You are a helpful assistant for personalized movie tagging. "
        "Your task is to select the most relevant profile cluster(s) for the given query."
    ),
    "LaMP_3_time": (
        "You are a helpful assistant for personalized product rating prediction. "
        "Your task is to select the most relevant profile cluster(s) for the given query."
    ),
    "LaMP_4_time": (
        "You are a helpful assistant for personalized news headline generation. "
        "Your task is to select the most relevant profile cluster(s) for the given query."
    ),
    "LaMP_5_time": (
        "You are a helpful assistant for personalized scholarly title generation. "
        "Your task is to select the most relevant profile cluster(s) for the given query."
    ),
    "LaMP_7_time": (
        "You are a helpful assistant for personalized tweet paraphrasing. "
        "Your task is to select the most relevant profile cluster(s) for the given query."
    ),
}


# ============================================================================
# Stage 2 header text for the selected unit (task-specific)
# ============================================================================

SELECTED_CLUSTER_HEADERS = {
    "LaMP_1_time": "The most relevant historical papers are as follows:",
    "LaMP_2_time": "The most relevant historical movie preferences are as follows:",
    "LaMP_3_time": "The most relevant historical reviews are as follows:",
    "LaMP_4_time": "The most relevant historical news profiles are as follows:",
    "LaMP_5_time": "The most relevant historical scholarly profiles are as follows:",
    "LaMP_7_time": "The most relevant historical tweets are as follows:",
}


# ============================================================================
# Prompt building helpers
# ============================================================================

def build_stage1_user_prompt(cluster_summaries, query_text):
    """
    Build the Stage 1 user prompt.
    
    Shows all unit summaries + the query and asks the model to pick a unit ID.
    Output format: <source>cluster_id</source>
    """
    lines = ["The user's historical profiles have been grouped into the following clusters:\n"]
    for cid in sorted(cluster_summaries.keys(), key=lambda x: int(x)):
        lines.append(f"Cluster {cid}: {cluster_summaries[cid]}")
    lines.append("")
    lines.append(
        "Based on the following query, please select the single most relevant cluster "
        "for generating a personalized response. "
        "Output ONLY the cluster number using <source>number</source> format."
    )
    lines.append("")
    lines.append(f"Query: {query_text}")
    return "\n".join(lines)


def extract_stage1_query_text(task, input_text):
    """
    Extract a cleaner query text for Stage 1 (identification).

    - Reuses each task's extract_query from TASK_CONFIG by default
    - Normalizes special return types (e.g. LaMP_1 returns a tuple)
    """
    config = TASK_CONFIG[task]
    extract_query_fn = config['extract_query']
    special_handling = config.get('special_handling', None)

    if special_handling == "lamp1":
        query_text, _, _ = extract_query_fn(input_text)
    else:
        query_text = extract_query_fn(input_text)

    if not isinstance(query_text, str):
        query_text = str(query_text)

    return query_text


def build_selected_clusters_block(task, cluster_content=None, placeholder=False):
    """
    Build the Stage 2 block that shows the selected unit content.

    - placeholder=True: use the {selected_clusters_info} placeholder (for RL/dev templates)
    - placeholder=False: use the actual unit content (for SFT samples)
    """
    header = SELECTED_CLUSTER_HEADERS.get(
        task, "The most relevant historical profiles are as follows:"
    )
    content = "{selected_clusters_info}" if placeholder else (cluster_content or "")
    return header + "\n" + content




def build_stage2_template(task, input_text):
    """
    Build the Stage 2 prompt template.
    
    Same structure as the standard SFT inference prompt, but the profile part is replaced by {selected_clusters_info}.
    The multi-turn scheduler fills in the full content of the selected unit at runtime.
    """
    config = TASK_CONFIG[task]
    instruction_template = config['get_instruction']()
    extract_query_fn = config['extract_query']
    query_suffix = config['query_suffix']
    special_handling = config.get('special_handling', None)

    if special_handling == "lamp1":
        query_text, ref1, ref2 = extract_query_fn(input_text)
        instruction = instruction_template.replace("{{ref1}}", ref1).replace("{{ref2}}", ref2)
        selected_block = build_selected_clusters_block(task, placeholder=True)
        template = selected_block + "\n" + instruction + "\n" + query_text
    else:
        query_text = extract_query_fn(input_text)
        selected_block = build_selected_clusters_block(task, placeholder=True)
        template = selected_block + "\n" + instruction_template + "\n" + query_text + query_suffix

    return template


def format_source_clusters(clusters_full, format_profile_fn):
    """
    Format the full unit contents as the source_clusters dict.
    
    Each value is the string of all profiles in that unit, formatted with format_profile,
    ready to be substituted into the Stage 2 {selected_clusters_info} placeholder.
    """
    source = {}
    for cid, profiles in clusters_full.items():
        source[cid] = format_profile_fn(profiles)
    return source


# ============================================================================
# Training data processing (SFT / RL split)
# ============================================================================

def process_train_data(input_file, sft_output, rl_output, task, rl_ratio=0.5, seed=42, shuffle_clusters=False, shuffle_map_file=None):
    """
    Process the full training set: 50/50 SFT/RL split + formatting for each.
    
    - SFT: two-stage dialogue (with assistant replies)
    - RL:  Stage 1 prompt; Stage 2 is assembled at runtime
    
    Input: train_final.jsonl (one query per line, with full unit contents + per-unit gains)
    """
    config = TASK_CONFIG[task]
    format_profile_content_fn = config['format_profile_content']
    extract_query_fn = config['extract_query']
    instruction_template = config['get_instruction']()
    query_suffix = config['query_suffix']
    special_handling = config.get('special_handling', None)
    
    summary_fn = CLUSTER_SUMMARY_FN[task]
    system_prompt = STAGE1_SYSTEM_PROMPTS[task]

    records = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    total = len(records)
    print(f"Loaded training data: {total} samples")

    # Split into SFT / RL
    random.seed(seed)
    rl_count = int(total * rl_ratio)
    rl_indices = set(random.sample(range(total), rl_count))
    print(f"SFT: {total - rl_count} samples ({(1-rl_ratio)*100:.0f}%), RL: {rl_count} samples ({rl_ratio*100:.0f}%)")

    sft_items = []
    rl_items = []
    shuffle_map_cache = {}  # user_id -> mapping, exported for reuse on dev

    for idx, record in enumerate(tqdm(records, desc="Processing train data")):
        # Each candidate is a sampled combination of elementary units (see module docstring),
        # and its gain is the gain of that whole combination.
        clusters_full = record.get('clusters', {})
        shapley = record.get('cluster_shapley_values', {})
        input_text = record['input']
        output_text = record['output']

        if not clusters_full or not shapley:
            continue

        # Shuffle unit IDs
        if shuffle_clusters:
            random.seed(seed + idx)
            clusters_full, mapping = shuffle_cluster_ids(clusters_full)
            shapley = {mapping[k]: v for k, v in shapley.items()}
            # Record the mapping for reuse on dev
            uid = record.get('user_id')
            if uid is not None and shuffle_map_file is not None:
                shuffle_map_cache[str(uid)] = mapping

        # Shared: unit summaries + Stage 1 prompt
        cluster_summaries = {cid: summary_fn(profs) for cid, profs in clusters_full.items()}
        stage1_query_text = extract_stage1_query_text(task, input_text)
        user_prompt = build_stage1_user_prompt(cluster_summaries, stage1_query_text)

        # Highest-gain candidate (i.e. the best sampled unit combination) = Stage 1 SFT target
        best_cid = max(shapley.keys(), key=lambda k: shapley[k])
        best_profiles = clusters_full.get(best_cid, [])

        if idx in rl_indices:
            # ============ RL format ============
            source_clusters = format_source_clusters(clusters_full, format_profile_content_fn)
            stage2_template = build_stage2_template(task, input_text)

            rl_item = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "source_clusters": source_clusters,
                "stage2_prompt_template": stage2_template,
                "ground_truth_segments_shapley": shapley,
                "ground_truth_output": output_text,
                "user_id": record.get('user_id'),
                "task": task
            }
            rl_items.append(rl_item)
        else:
            # ============ SFT two-stage dialogue ============
            # Turn 1 assistant: pick the highest-gain unit
            turn1_assistant = f"<source>{best_cid}</source>"

            # Turn 2 user: full profiles of the selected unit + instruction + query
            profile_text = format_profile_content_fn(best_profiles)
            selected_block = build_selected_clusters_block(task, cluster_content=profile_text, placeholder=False)

            if special_handling == "lamp1":
                query_text, ref1, ref2 = extract_query_fn(input_text)
                instruction = instruction_template.replace("{{ref1}}", ref1).replace("{{ref2}}", ref2)
                turn2_user = selected_block + "\n" + instruction + "\n" + query_text
            else:
                query_text = extract_query_fn(input_text)
                turn2_user = selected_block + "\n" + instruction_template + "\n" + query_text + query_suffix

            turn2_assistant = f"<result>{output_text}</result>"

            sft_item = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": turn1_assistant},
                    {"role": "user", "content": turn2_user},
                    {"role": "assistant", "content": turn2_assistant}
                ]
            }
            sft_items.append(sft_item)

    # Save SFT
    os.makedirs(os.path.dirname(sft_output) if os.path.dirname(sft_output) else '.', exist_ok=True)
    with open(sft_output, 'w', encoding='utf-8') as f:
        for item in sft_items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"✅ SFT data: {sft_output} ({len(sft_items)} samples)")

    # Save RL
    os.makedirs(os.path.dirname(rl_output) if os.path.dirname(rl_output) else '.', exist_ok=True)
    with open(rl_output, 'w', encoding='utf-8') as f:
        for item in rl_items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"✅ RL data:  {rl_output} ({len(rl_items)} samples)")

    # Save the shuffle mapping for reuse on dev
    if shuffle_clusters and shuffle_map_file and shuffle_map_cache:
        with open(shuffle_map_file, 'w', encoding='utf-8') as f:
            json.dump(shuffle_map_cache, f, ensure_ascii=False)
        print(f"✅ Shuffle map saved: {shuffle_map_file} ({len(shuffle_map_cache)} users)")


# ============================================================================
# Dev data processing
# ============================================================================

def process_dev_data(input_file, output_file, task, shuffle_clusters=False, seed=42, shuffle_map_file=None):
    """
    Convert dev data to the test format (with stage2_prompt_template, without gains).
    
    Input: dev_clustered.jsonl (grouped by user; each user has unit ID lists + profile + queries).
    Expanded to one query per line.
    """
    config = TASK_CONFIG[task]
    format_profile_content_fn = config['format_profile_content']
    summary_fn = CLUSTER_SUMMARY_FN[task]
    system_prompt = STAGE1_SYSTEM_PROMPTS[task]

    users_data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                users_data.append(json.loads(line))

    print(f"Loaded dev data: {len(users_data)} users")

    # Load the shuffle mapping saved by the train step
    shuffle_map_loaded = {}
    if shuffle_clusters and shuffle_map_file and os.path.isfile(shuffle_map_file):
        with open(shuffle_map_file, 'r', encoding='utf-8') as f:
            shuffle_map_loaded = json.load(f)
        print(f"Loaded shuffle map: {shuffle_map_file} ({len(shuffle_map_loaded)} users)")

    output_records = []
    for user_idx, user in enumerate(tqdm(users_data, desc="Processing dev data")):
        clusters_ids = user.get('clusters', {})
        profiles = user.get('profile', [])
        queries = user.get('queries', [])
        user_id = user.get('user_id')

        # Build profile_id -> profile mapping
        profile_map = {p['profile_id']: p for p in profiles}

        # Resolve full unit contents (ID -> full profile)
        clusters_full = {}
        for cid, pids in clusters_ids.items():
            clusters_full[cid] = [profile_map[pid] for pid in pids if pid in profile_map]

        # Shuffle unit IDs (reuse the train mapping when available for consistency)
        if shuffle_clusters:
            uid_str = str(user_id)
            if uid_str in shuffle_map_loaded:
                # Reuse the exact mapping from train
                mapping = shuffle_map_loaded[uid_str]
                clusters_full = {mapping[k]: v for k, v in clusters_full.items()}
            else:
                # User only in dev: shuffle randomly
                random.seed(seed + user_idx)
                clusters_full, _ = shuffle_cluster_ids(clusters_full)

        # source_clusters (without prefix)
        source_clusters = format_source_clusters(clusters_full, format_profile_content_fn)

        # Unit summaries (shared per user, not recomputed per query)
        cluster_summaries = {}
        for cid, profs in clusters_full.items():
            cluster_summaries[cid] = summary_fn(profs)

        for query in queries:
            input_text = query['input']
            stage1_query_text = extract_stage1_query_text(task, input_text)

            # Stage 1 messages
            user_prompt = build_stage1_user_prompt(cluster_summaries, stage1_query_text)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            # Build the stage2 prompt template (consistent with the RL data)
            stage2_template = build_stage2_template(task, input_text)

            # Assemble the output (with stage2_prompt_template, without gains)
            out = {}
            out["messages"] = messages
            out["source_clusters"] = source_clusters
            out["stage2_prompt_template"] = stage2_template
            out["ground_truth_output"] = query['output']
            out["user_id"] = user_id
            out["task"] = task

            output_records.append(out)

    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for rec in output_records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    print(f"✅ Dev data done: {output_file} ({len(output_records)} samples)")


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Build datasets for two-stage training (SFT/RL split + formatting)')
    parser.add_argument('--task', type=str, required=True,
                        choices=list(TASK_CONFIG.keys()),
                        help='LaMP task name')
    parser.add_argument('--train_input', type=str, required=True,
                        help='Training data path (train_final.jsonl)')
    parser.add_argument('--dev_input', type=str, required=True,
                        help='Dev data path (dev_clustered.jsonl)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory')
    parser.add_argument('--rl_ratio', type=float, default=0.5,
                        help='Fraction of training data used for RL (default 0.5)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default 42)')
    parser.add_argument('--shuffle_clusters', action='store_true',
                        help='Shuffle unit IDs (prevents the model from always picking 0)')

    args = parser.parse_args()

    sft_output = os.path.join(args.output_dir, 'train_sft.jsonl')
    rl_output = os.path.join(args.output_dir, 'train_rl.jsonl')
    dev_output = os.path.join(args.output_dir, 'dev.jsonl')

    print(f"Task: {args.task}")
    print(f"Train input: {args.train_input}")
    print(f"Dev input: {args.dev_input}")
    print(f"Output dir: {args.output_dir}")
    print(f"RL ratio: {args.rl_ratio}, seed: {args.seed}")
    print()

    if args.shuffle_clusters:
        print("⚠️  Unit ID shuffling enabled (shuffle_clusters)")
    print()

    shuffle_map_file = os.path.join(args.output_dir, 'shuffle_map.json') if args.shuffle_clusters else None

    process_train_data(args.train_input, sft_output, rl_output, args.task, args.rl_ratio, args.seed, args.shuffle_clusters, shuffle_map_file)
    print()
    process_dev_data(args.dev_input, dev_output, args.task, args.shuffle_clusters, args.seed, shuffle_map_file)
