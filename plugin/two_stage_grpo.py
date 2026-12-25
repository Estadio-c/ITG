import json
import re
from typing import Dict, List, Union

from swift.plugin import ORM, orms
from swift.plugin.multi_turn import MultiTurnScheduler, multi_turns
from swift.utils import get_logger

logger = get_logger()
"""
ms-swift plugin for ITG two-turn GRPO training.

Registers:
    multi_turn_scheduler  lamp_cluster            identify -> generate rollout
    reward_funcs          lamp_cluster_selection  RL Stage I  (utility gain of the identified unit)
                          lamp_two_stage_rouge    RL Stage II (ROUGE-L of the final answer)
                          lamp_two_stage_exact    exact match (classification tasks; not used for LaMP-4/5/7)

Loaded by the RL scripts via --external_plugins ../plugin/two_stage_grpo.py
"""


class LaMPClusterScheduler(MultiTurnScheduler):
    """
    Multi-turn scheduler for LaMP two-stage identify-then-generate.

    The training stage is controlled by --max_turns:
      max_turns=1 -> Stage 1 only (identification); check_finished returns True after turn 1
      max_turns=2 -> Stage 1 + Stage 2; step() builds the Stage 2 prompt after turn 1

    Stage 1 output format: <source>cluster_id</source>
    Stage 2 output format: <result>answer</result>
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def step(self, infer_request, response_choice, current_turn):
        """
        Transition from turn 1 to turn 2.

        Parse the unit ID selected in Stage 1, take its full content from source_clusters,
        fill stage2_prompt_template with it and append it as a new user message.
        """
        stage1_output = response_choice.message.content

        # Parse <source>cluster_id</source>
        selected_id = self._parse_cluster_id(stage1_output)

        # Read fields from data_dict
        source_clusters = infer_request.data_dict.get('source_clusters', {})
        stage2_template = infer_request.data_dict.get('stage2_prompt_template', '')

        # source_clusters may have been serialized as a string
        if isinstance(source_clusters, str):
            try:
                source_clusters = json.loads(source_clusters)
            except json.JSONDecodeError:
                source_clusters = {}

        # Drop None values padded in by the datasets library
        source_clusters = {k: v for k, v in source_clusters.items() if v is not None}

        # Get the full profile content of the selected unit
        if selected_id is not None and selected_id in source_clusters:
            selected_info = source_clusters[selected_id]
        else:
            # Parse failure or invalid ID -> fallback: concatenate all units
            logger.warning(
                f"[LaMPCluster] Invalid unit ID: selected={selected_id}, "
                f"available={list(source_clusters.keys())}. Falling back to all units."
            )
            selected_info = "\n".join(source_clusters.values()) if source_clusters else "None"

        # Fill the Stage 2 template
        stage2_prompt = stage2_template.replace('{selected_clusters_info}', selected_info)

        # Append the Stage 2 user message
        infer_request.messages.append({'role': 'user', 'content': stage2_prompt})

        return {
            'infer_request': infer_request,
            'rollout_infos': {
                'selected_cluster_id': selected_id,
            }
        }

    @staticmethod
    def _parse_cluster_id(text):
        """Parse <source>cluster_id</source> from model output; return the unit ID string or None.
        
        Accepts several forms: <source>0</source>, <source>Cluster 2</source>, <source>cluster_0</source>
        """
        match = re.search(r'<source>(.*?)</source>', text)
        if not match:
            return None
        raw = match.group(1).strip()
        # Plain number
        if raw.isdigit():
            return raw
        # Extract the numeric part: "Cluster 2" -> "2", "cluster_0" -> "0"
        num_match = re.search(r'(\d+)', raw)
        if num_match:
            return num_match.group(1)
        return raw


# Register the scheduler
multi_turns['lamp_cluster'] = LaMPClusterScheduler


# ============================================================================
# Stage I reward: identification reward (offline preference utility gain)
# ============================================================================

class LaMPClusterSelectionReward(ORM):
    """
    Stage I reward function.

    The precomputed utility gain of the selected unit (stored as its "Shapley" value) is the reward:
    - High gain (the unit helps the final answer a lot) -> high reward
    - Low gain -> low reward
    - Malformed output (no <source> tag) or a non-existent unit ID -> format_penalty

    Required dataset column: ground_truth_segments_shapley (dict: cluster_id -> gain)
    """

    def __init__(self, format_penalty=-0.5, args=None, **kwargs):
        super().__init__()
        self.format_penalty = format_penalty

    def __call__(self, completions, ground_truth_segments_shapley, **kwargs):
        """
        Args:
            completions: list of model outputs [batch_size]
            ground_truth_segments_shapley: list of gain dicts [batch_size]
                each element looks like {"0": 0.45, "1": 0.32, "2": 0.08}
        Returns:
            rewards: [batch_size]
        """
        rewards = []

        for idx, (comp, shapley) in enumerate(
            zip(completions, ground_truth_segments_shapley)
        ):
            # Handle possible string serialization
            if isinstance(shapley, str):
                try:
                    shapley = json.loads(shapley)
                except json.JSONDecodeError:
                    shapley = {}

            # Parse <source>cluster_id</source> (also accepts "Cluster 2", "cluster_0", etc.)
            selected_id = LaMPClusterScheduler._parse_cluster_id(comp)
            if selected_id is None:
                logger.info(
                    f"[Phase1] Sample {idx}: malformed output, no <source> tag. "
                    f"Output: {comp[:80]}..."
                )
                rewards.append(self.format_penalty)
                continue

            if selected_id in shapley and shapley[selected_id] is not None:
                reward = float(shapley[selected_id])
                logger.info(
                    f"[Phase1] Sample {idx}: selected unit={selected_id}, "
                    f"Shapley={reward:.4f}"
                )
                rewards.append(reward)
            else:
                # Drop None values padded in by the datasets library; keep valid keys only
                valid_keys = [k for k, v in shapley.items() if v is not None]
                logger.info(
                    f"[Phase1] Sample {idx}: invalid unit ID={selected_id}, "
                    f"available={valid_keys}"
                )
                rewards.append(self.format_penalty)

        return rewards


# Register the Stage I reward
orms['lamp_cluster_selection'] = LaMPClusterSelectionReward


# ============================================================================
# Stage II reward: ROUGE-L (generation tasks LaMP_4/5/7)
# ============================================================================

class LaMPTwoStageRougeReward(ORM):
    """
    Stage II reward function (ROUGE-L).

    Takes the last assistant reply (the Stage 2 output) from the full dialogue history,
    extracts the <result>...</result> content and computes ROUGE-L F1 against ground_truth_output.
    This reward optimizes both Stage 1 and Stage 2 (the whole trajectory shares one reward).

    Required dataset column: ground_truth_output (str)
    """

    def __init__(self, penalty=-0.5, args=None, **kwargs):
        super().__init__()
        self.penalty = penalty

        # Import once at construction time instead of on every call
        import jieba
        from rouge_chinese import Rouge
        self.jieba = jieba
        self.rouge = Rouge()

    def __call__(self, completions, ground_truth_output, **kwargs):
        """
        Args:
            completions: model outputs (final output for single-turn; may be incomplete for multi-turn)
            ground_truth_output: list of ground-truth answers [batch_size]
            **kwargs: contains messages (full dialogue history, used for multi-turn)
        Returns:
            rewards: [batch_size]
        """
        messages_list = kwargs.get('messages', [])
        rewards = []

        for idx, gt in enumerate(ground_truth_output):
            comp = self._get_last_assistant(messages_list, idx, completions)
            rewards.append(self._compute_rouge(comp, gt, idx))

        return rewards

    def _get_last_assistant(self, messages_list, idx, completions):
        """Get the last assistant reply from messages; fall back to completions"""
        if messages_list and idx < len(messages_list):
            assts = [
                m['content'] for m in messages_list[idx]
                if m['role'] == 'assistant'
            ]
            if assts:
                return assts[-1]
        # Fallback: use completions directly (single-turn or no messages)
        return completions[idx] if idx < len(completions) else ""

    def _compute_rouge(self, comp, gt, idx):
        """Compute ROUGE-L F1 for a single sample"""
        try:
            match = re.search(r'<result>(.*?)</result>', comp, re.DOTALL)
            if not match:
                logger.info(
                    f"[Phase2 Rouge] Sample {idx}: no <result> tag. "
                    f"Output: {comp[:80]}..."
                )
                return self.penalty

            pred = " ".join(self.jieba.cut(match.group(1).strip().lower()))
            ref = " ".join(self.jieba.cut(str(gt).strip().lower()))

            if not pred.split() or not ref.split():
                return self.penalty

            scores = self.rouge.get_scores(pred, ref)
            rouge_l = float(scores[0]["rouge-l"]["f"])

            logger.info(f"[Phase2 Rouge] Sample {idx}: ROUGE-L={rouge_l:.4f}")
            return rouge_l

        except Exception as e:
            logger.warning(f"[Phase2 Rouge] Sample {idx}: scoring error {e}")
            return self.penalty


# Register the Stage II ROUGE reward
orms['lamp_two_stage_rouge'] = LaMPTwoStageRougeReward


# ============================================================================
# Stage II reward: exact match (classification tasks LaMP_1/2/3)
# ============================================================================

class LaMPTwoStageExactMatchReward(ORM):
    """
    Stage II reward function (exact match).

    Extracts the <result>...</result> content of the last assistant reply
    and compares it with ground_truth_output: correct_reward on an exact match, otherwise penalty.

    Required dataset column: ground_truth_output (str)
    """

    def __init__(self, correct_reward=1.0, penalty=-0.5, args=None, **kwargs):
        super().__init__()
        self.correct_reward = correct_reward
        self.penalty = penalty

    def __call__(self, completions, ground_truth_output, **kwargs):
        messages_list = kwargs.get('messages', [])
        rewards = []

        for idx, gt in enumerate(ground_truth_output):
            # Get the last assistant reply
            if messages_list and idx < len(messages_list):
                assts = [
                    m['content'] for m in messages_list[idx]
                    if m['role'] == 'assistant'
                ]
                comp = assts[-1] if assts else ""
            else:
                comp = completions[idx] if idx < len(completions) else ""

            # Extract the <result>...</result> content
            match = re.search(r'<result>(.*?)</result>', comp, re.DOTALL)
            if match:
                pred = match.group(1).strip()
            else:
                pred = comp.replace("<result>", "").replace("</result>", "").strip()

            gt_str = str(gt).strip()

            if pred == gt_str:
                rewards.append(self.correct_reward)
            else:
                rewards.append(self.penalty)

        return rewards


# Register the Stage II exact-match reward
orms['lamp_two_stage_exact'] = LaMPTwoStageExactMatchReward