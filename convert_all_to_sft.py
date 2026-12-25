"""
Convert merged LaMP data into the SFT training format and the raw RL format.
Supports LaMP_1/2/3/4/5/7_time.

SFT data (50%): no user profile; a plain system + query -> answer dialogue
RL data (50%): top-k profiles in the original format {id, input, profile, user_id, output}

SFT format:
{
    "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "<result>...</result>"}
    ]
}
Raw RL format (v1):
{
    "id": "...", "input": "...", "profile": [...], "user_id": ..., "output": "..."
}
Output is JSONL (one JSON object per line)
"""

import json
import argparse
import random
from tqdm import tqdm


# ============================================================================
# LaMP_1: Citation Identification
# ============================================================================
def format_profile_content_lamp1(profile_list):
    """LaMP_1: format citation profiles (content only, no prefix)"""
    if len(profile_list) == 0:
        return ""
    profile_text = ""
    for p in profile_list:
        profile_text += f"'title': '{p['title']}'\n"
    return profile_text


def format_profile_lamp1(profile_list):
    """LaMP_1: format citation profiles (with prefix)"""
    content = format_profile_content_lamp1(profile_list)
    if not content:
        return ""
    return "The historical profiles are as follows:\n" + content


def get_system_prompt_lamp1():
    return "You are a helpful assistant that helps users choose the most relevant citation based on their preferences."


def get_instruction_lamp1():
    return (
        "Please choose one of the following two references that is more relevant to the user's input title.\n"
        "[1] {{ref1}}\n[2] {{ref2}}\n"
        "Please answer with '[1]' or '[2]' wrapped in <result></result> tags without explanation."
    )


def extract_query_lamp1(input_text):
    """Extract the query and the two reference candidates from input"""
    # Extract the title and the two references
    import re
    pattern = r'"(.*?)"'
    matches = re.findall(pattern, input_text)
    if len(matches) >= 3:
        title = matches[0]
        ref1 = matches[1]
        ref2 = matches[2]
        return f"'title': {title}", ref1, ref2
    return input_text, "", ""


# ============================================================================
# LaMP_2: Movie Tagging
# ============================================================================
def format_profile_content_lamp2(profile_list):
    """LaMP_2: format movie tag profiles (content only, no prefix)"""
    if len(profile_list) == 0:
        return ""
    profile_text = ""
    for p in profile_list:
        profile_text += f"'description': '{p['description']}' 'tag': '{p['tag']}'\n"
    return profile_text


def format_profile_lamp2(profile_list):
    """LaMP_2: format movie tag profiles (with prefix)"""
    content = format_profile_content_lamp2(profile_list)
    if not content:
        return ""
    return "The historical profiles are as follows:\n" + content


def get_system_prompt_lamp2():
    return (
        "You are a helpful assistant that predicts movie tags based on user preferences. "
        "Please select the most relevant tag from the given options based on the user's historical profiles and current query."
    )


def get_instruction_lamp2():
    return (
        "Based on the historical profiles provided, please select the tag from "
        "[sci-fi, based on a book, comedy, action, twist ending, dystopia, dark comedy, classic, psychology, fantasy, romance, thought-provoking, social commentary, violence, true story] "
        "that is most relevant to the user's input description. "
        "Please answer with the tag name wrapped in <result></result> tags without explanation."
    )


def extract_query_lamp2(input_text):
    """Extract the query description from input"""
    if "description:" in input_text:
        return f"'description': '{input_text.split('description:')[-1].strip()}'"
    return input_text


# ============================================================================
# LaMP_3: Product Rating
# ============================================================================
def format_profile_content_lamp3(profile_list):
    """LaMP_3: format rating profiles (content only, no prefix)"""
    if len(profile_list) == 0:
        return ""
    profile_text = ""
    for p in profile_list:
        # Extract the score (1-5)
        score = p.get('rate', p.get('score', 3))
        try:
            score = int(round(float(score), 0))
            score = max(1, min(5, score))  # Clamp to 1-5
        except:
            score = 3
        profile_text += f"{score} is the score for \"{p['text']}\"."
    return profile_text


def format_profile_lamp3(profile_list):
    """LaMP_3: format rating profiles (no prefix; same as the content version)"""
    return format_profile_content_lamp3(profile_list)


def get_system_prompt_lamp3():
    return "You are a helpful assistant that predicts product ratings based on user preferences."


def get_instruction_lamp3():
    return (
        "What is the score of the following review on a scale of 1 to 5? "
        "Please answer with the score wrapped in <result></result> tags without further explanation."
    )


def extract_query_lamp3(input_text):
    """Extract the review text from input"""
    if "review:" in input_text:
        return input_text.split("review:")[-1].strip()
    return input_text


# ============================================================================
# LaMP_4: News Headline Generation
# ============================================================================
def format_profile_content_lamp4(profile_list):
    """LaMP_4: format news headline profiles (content only, no prefix)"""
    if len(profile_list) == 0:
        return ""
    profile_text = ""
    for p in profile_list:
        profile_text += f"'text': '{p['text']}' 'title': '{p['title']}'\n"
    return profile_text


def format_profile_lamp4(profile_list):
    """LaMP_4: format news headline profiles (with prefix)"""
    content = format_profile_content_lamp4(profile_list)
    if not content:
        return ""
    return "The historical profiles are as follows:\n" + content


def get_system_prompt_lamp4():
    return "You are a helpful assistant that generates news headlines based on user preferences."


def get_instruction_lamp4():
    return (
        "Based on the historical profiles provided, please generate a title for the given user's input text. "
        "Please answer with the title wrapped in <result></result> tags without any other explanation, and use only English."
    )


def extract_query_lamp4(input_text):
    """Extract the article text from input"""
    if "article:" in input_text:
        return f"'text': '{input_text.split('article:')[-1].strip()}'"
    return input_text


# ============================================================================
# LaMP_5: Scholarly Title Generation
# ============================================================================
def format_profile_content_lamp5(profile_list):
    """LaMP_5: format scholarly title profiles (content only, no prefix)"""
    if len(profile_list) == 0:
        return ""
    profile_text = ""
    for p in profile_list:
        profile_text += f"'abstract': '{p['abstract']}' 'title': '{p['title']}'\n"
    return profile_text


def format_profile_lamp5(profile_list):
    """LaMP_5: format scholarly title profiles (with prefix)"""
    content = format_profile_content_lamp5(profile_list)
    if not content:
        return ""
    return "The historical profiles are as follows:\n" + content


def get_system_prompt_lamp5():
    return "You are a helpful assistant that generates scholarly paper titles based on user preferences."


def get_instruction_lamp5():
    return (
        "Based on the historical profiles provided, please generate a title for the given user's input abstract. "
        "Please answer with the title wrapped in <result></result> tags without any other explanation, and use only English."
    )


def extract_query_lamp5(input_text):
    """Extract the abstract text from input"""
    if "paper:" in input_text:
        return f"'abstract': '{input_text.split('paper:')[-1].strip()}'"
    return input_text


# ============================================================================
# LaMP_7: Tweet Paraphrasing
# ============================================================================
def format_profile_content_lamp7(profile_list):
    """LaMP_7: format tweet profiles (content only, no prefix)"""
    if len(profile_list) == 0:
        return ""
    profile_text = ""
    for p in profile_list:
        profile_text += f"'tweet': '{p['text']}'\n"
    return profile_text


def format_profile_lamp7(profile_list):
    """LaMP_7: format tweet profiles (with prefix)"""
    content = format_profile_content_lamp7(profile_list)
    if not content:
        return ""
    return "The historical tweets are as follows:\n" + content


def get_system_prompt_lamp7():
    return "You are a helpful assistant that paraphrases tweets based on user's writing style."


def get_instruction_lamp7():
    return (
        "Based on the style pattern of the historical tweets provided, please paraphrase the user's input tweet. "
        "Please answer with the paraphrased tweet wrapped in <result></result> tags without any other explanation, and use only English."
    )


def extract_query_lamp7(input_text):
    """Extract the tweet text from input"""
    if ":" in input_text:
        return input_text.split(":", 1)[-1].strip()
    return input_text


# ============================================================================
# Task dispatcher
# ============================================================================
TASK_CONFIG = {
    "LaMP_1_time": {
        "format_profile": format_profile_lamp1,
        "format_profile_content": format_profile_content_lamp1,
        "get_system_prompt": get_system_prompt_lamp1,
        "get_instruction": get_instruction_lamp1,
        "extract_query": extract_query_lamp1,
        "query_suffix": "",
        "special_handling": "lamp1"
    },
    "LaMP_2_time": {
        "format_profile": format_profile_lamp2,
        "format_profile_content": format_profile_content_lamp2,
        "get_system_prompt": get_system_prompt_lamp2,
        "get_instruction": get_instruction_lamp2,
        "extract_query": extract_query_lamp2,
        "query_suffix": "\n'tag':",
        "special_handling": None
    },
    "LaMP_3_time": {
        "format_profile": format_profile_lamp3,
        "format_profile_content": format_profile_content_lamp3,
        "get_system_prompt": get_system_prompt_lamp3,
        "get_instruction": get_instruction_lamp3,
        "extract_query": extract_query_lamp3,
        "query_suffix": "\n'score':\nPlease answer the score without any explanation.",
        "special_handling": None
    },
    "LaMP_4_time": {
        "format_profile": format_profile_lamp4,
        "format_profile_content": format_profile_content_lamp4,
        "get_system_prompt": get_system_prompt_lamp4,
        "get_instruction": get_instruction_lamp4,
        "extract_query": extract_query_lamp4,
        "query_suffix": "\n'title':",
        "special_handling": None
    },
    "LaMP_5_time": {
        "format_profile": format_profile_lamp5,
        "format_profile_content": format_profile_content_lamp5,
        "get_system_prompt": get_system_prompt_lamp5,
        "get_instruction": get_instruction_lamp5,
        "extract_query": extract_query_lamp5,
        "query_suffix": "\n'title':",
        "special_handling": None
    },
    "LaMP_7_time": {
        "format_profile": format_profile_lamp7,
        "format_profile_content": format_profile_content_lamp7,
        "get_system_prompt": get_system_prompt_lamp7,
        "get_instruction": get_instruction_lamp7,
        "extract_query": extract_query_lamp7,
        "query_suffix": "",
        "special_handling": None
    }
}


def convert_to_raw_format(input_file, output_file, task="LaMP_2_time", rl_top_k=15):
    """Write data in the original format, keeping only the top-k profiles
    
    Args:
        input_file: input file path
        output_file: output file path
        task: task name
        rl_top_k: number of top profiles to keep (default 15)
    """
    if task not in TASK_CONFIG:
        raise ValueError(f"Unsupported task: {task}. Supported tasks: {list(TASK_CONFIG.keys())}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} samples")
    
    raw_data = []
    for item in tqdm(data, desc="Converting data"):
        # Keep the top-k profiles and add profile_id
        profiles = item.get('profile', [])[:rl_top_k]
        for pid, p in enumerate(profiles):
            p['profile_id'] = pid
        raw_item = {
            'id': item['id'],
            'input': item['input'],
            'profile': profiles,
            'user_id': item.get('user_id'),
            'output': item['output']
        }
        raw_data.append(raw_item)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in raw_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✅ Raw-format conversion done!")
    print(f"Output file: {output_file}")
    print(f"{len(raw_data)} samples in total, each with the top {rl_top_k} profiles")


def convert_to_sft_format(input_file, output_file, task="LaMP_2_time", top_k=5, 
                          generate_rl=False, rl_output_file=None, rl_ratio=0.5, 
                          rl_top_k=15, seed=42):
    """Convert the data format
    
    Args:
        input_file: input file path
        output_file: SFT output file path
        task: task name
        top_k: number of profiles for SFT data (SFT currently uses no profile; kept for compatibility)
        generate_rl: whether to generate the RL dataset
        rl_output_file: RL dataset output path
        rl_ratio: fraction of data used for RL (default 0.5)
        rl_top_k: number of top profiles for RL data (default 15)
        seed: random seed
    """
    
    if task not in TASK_CONFIG:
        raise ValueError(f"Unsupported task: {task}. Supported tasks: {list(TASK_CONFIG.keys())}")
    
    config = TASK_CONFIG[task]
    
    # Load the input data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} samples")
    
    # Split the data first if the RL dataset is requested
    rl_data_indices = set()
    if generate_rl and rl_output_file:
        random.seed(seed)
        total_count = len(data)
        rl_count = int(total_count * rl_ratio)
        rl_data_indices = set(random.sample(range(total_count), rl_count))
        print(f"RL dataset: {rl_count} samples ({rl_ratio*100:.0f}%)")
        print(f"  RL profiles: top {rl_top_k}")
        print(f"SFT dataset: {total_count - rl_count} samples ({(1-rl_ratio)*100:.0f}%)")
        print(f"  SFT carries no profile")
    
    # Get the task config (function references)
    get_system_prompt_fn = config['get_system_prompt']
    get_instruction_fn = config['get_instruction']
    extract_query_fn = config['extract_query']
    query_suffix = config['query_suffix']
    special_handling = config.get('special_handling', None)
    
    # Call the functions to get the content
    system_content = get_system_prompt_fn()
    instruction_template = get_instruction_fn()
    
    # Convert the data
    converted_data = []
    rl_data = []
    
    for idx, item in enumerate(tqdm(data, desc="Converting data")):
        # Check whether this sample belongs to the RL split
        if generate_rl and idx in rl_data_indices:
            # RL data: original format with the top rl_top_k profiles and profile_id
            profiles = item.get('profile', [])[:rl_top_k]
            for pid, p in enumerate(profiles):
                p['profile_id'] = pid
            rl_item = {
                'id': item['id'],
                'input': item['input'],
                'profile': profiles,
                'user_id': item.get('user_id'),
                'output': item['output']
            }
            rl_data.append(rl_item)
        else:
            # SFT data: no profile, system + instruction + query -> answer
            input_text = item['input']
            
            # Build the user content (no profile)
            if special_handling == "lamp1":
                query, ref1, ref2 = extract_query_fn(input_text)
                instruction_with_refs = instruction_template.replace("{{ref1}}", ref1).replace("{{ref2}}", ref2)
                user_content = instruction_with_refs + "\n" + query
            else:
                query = extract_query_fn(input_text)
                user_content = instruction_template + "\n" + query + query_suffix
            
            # Build the assistant content (always wrapped in <result></result>)
            output = item['output']
            assistant_content = f"<result>{output}</result>"
            
            # Build the final format
            sft_item = {
                "messages": [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content}
                ]
            }
            converted_data.append(sft_item)
    
    # Write the SFT output file (JSONL)
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in converted_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✅ SFT conversion done!")
    print(f"Output file: {output_file}")
    print(f"{len(converted_data)} samples in total")
    
    # Write the RL output file (if requested)
    if generate_rl and rl_output_file and len(rl_data) > 0:
        with open(rl_output_file, 'w', encoding='utf-8') as f:
            for item in rl_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"\n✅ Raw RL data (v1) conversion done!")
        print(f"Output file: {rl_output_file}")
        print(f"{len(rl_data)} samples in total")
        print(f"Each sample carries the top {rl_top_k} profiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert LaMP data to the SFT format')
    parser.add_argument('--input', type=str, required=True,
                        help='Input file path (merged data)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output file path (SFT JSONL)')
    parser.add_argument('--task', type=str, required=True,
                        choices=list(TASK_CONFIG.keys()),
                        help='Task name')
    parser.add_argument('--raw_output', action='store_true',
                        help='Write data in the raw format directly (for the dev set)')
    parser.add_argument('--generate_rl', action='store_true',
                        help='Generate the RL dataset (sampled from the training set)')
    parser.add_argument('--rl_output', type=str, default=None,
                        help='RL dataset output file path')
    parser.add_argument('--rl_ratio', type=float, default=0.5,
                        help='Fraction of data used for RL (default 0.5)')
    parser.add_argument('--rl_top_k', type=int, default=15,
                        help='Number of top profiles for RL/raw data (default 15)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default 42)')
    
    args = parser.parse_args()
    
    if args.raw_output:
        # Raw-format output (for the dev set)
        convert_to_raw_format(
            args.input, args.output, args.task, args.rl_top_k
        )
    else:
        # SFT + RL conversion (for the training set)
        convert_to_sft_format(
            args.input, args.output, args.task, 5,
            args.generate_rl, args.rl_output, args.rl_ratio, 
            args.rl_top_k, args.seed
        )
