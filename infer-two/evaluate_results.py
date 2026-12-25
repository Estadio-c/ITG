"""
Evaluate generated results.
Computes the metrics for all LaMP tasks.
"""

import json
import re
import argparse
import numpy as np
import sys
import os

# Add the repo root to sys.path so the top-level metrics package can be imported
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CURRENT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from metrics.eval_metrics import LaMPEvaluation


def extract_result_content(text):
    """Extract the content inside <result>...</result>"""
    match = re.search(r'<result>(.*?)</result>', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def load_results(result_file):
    """Load inference results in JSONL format"""
    results = []
    with open(result_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    return results


def evaluate(result_file, task="LaMP_2_time", output_file=None):
    """
    Evaluate inference results (all LaMP tasks).
    
    Args:
        result_file: path to the inference results (JSONL)
        task: task name (LaMP_1/2/3/4/5/7_time)
        output_file: path for detailed per-sample results (optional)
    
    Returns:
        overall_scores: dict of metric scores
    """
    # Load results
    results = load_results(result_file)
    print(f"Samples: {len(results)}")
    
    # Extract predictions and labels (strip the <result> tags)
    predictions = []
    ground_truths = []
    
    for item in results:
        generated = extract_result_content(item['generated'])
        predictions.append(generated)
        
        ground_truth = extract_result_content(item['ground_truth'])
        ground_truths.append(ground_truth)
    
    # Light post-processing (strip quotes and extra whitespace)
    # Note: the <result> tags already give plain text,
    # so CFRAG's JSON-oriented post_process is not needed
    def simple_clean(text):
        """Strip surrounding quotes and whitespace"""
        text = str(text).strip()
        # Remove surrounding single or double quotes
        if (text.startswith('"') and text.endswith('"')) or \
           (text.startswith("'") and text.endswith("'")):
            text = text[1:-1]
        return text.strip()
    
    processed_preds = [simple_clean(p) for p in predictions]
    processed_labels = [simple_clean(g) for g in ground_truths]
    
    # Show examples
    print(f"\nExamples (first 3):")
    for i in range(min(3, len(processed_preds))):
        pred_str = str(processed_preds[i])[:50]
        label_str = str(processed_labels[i])[:50]
        print(f"  [{i+1}] Pred: {pred_str:<50} | Label: {label_str}")
    
    # Compute metrics per sample (avg=False, consistent with CFRAG)
    eval_method = LaMPEvaluation(task)
    per_sample_scores = eval_method.compute_metrics(processed_preds, processed_labels, avg=False)
    
    # Average the metrics
    overall_scores = {k: float(np.mean(v)) for k, v in per_sample_scores.items()}
    
    # Print the results
    print(f"\nEvaluation results:")
    for metric_name, value in overall_scores.items():
        print(f"  {metric_name.upper()}: {value:.4f}")
    
    # Save detailed results if an output file is given
    if output_file:
        detailed_results = []
        for i in range(len(results)):
            item_result = {
                "index": i,
                "generated": predictions[i],
                "ground_truth": ground_truths[i],
                "processed_pred": processed_preds[i],
                "processed_label": processed_labels[i]
            }
            # Add per-sample scores
            for metric_name in per_sample_scores.keys():
                item_result[metric_name] = float(per_sample_scores[metric_name][i])
            detailed_results.append(item_result)
        
        # Save detailed results
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                "task": task,
                "overall_scores": overall_scores,
                "per_sample_results": detailed_results
            }, f, indent=2, ensure_ascii=False)
        print(f"Detailed results saved to: {output_file}")
    
    return overall_scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate model inference results")
    parser.add_argument("--result_file", type=str, default="infer_results.jsonl",
                       help="Path to the inference results (JSONL)")
    parser.add_argument("--task", type=str, default="LaMP_2_time",
                       help="Task name")
    parser.add_argument("--output_file", type=str, default=None,
                       help="Path for detailed per-sample results (optional)")
    
    args = parser.parse_args()
    
    evaluate(args.result_file, args.task, args.output_file)


if __name__ == "__main__":
    main()
