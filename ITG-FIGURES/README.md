# LaMP-4 RL Training Reward Curves: ITG vs. Ablations

## Layout

```
plot/
  plot_lamp4_reward.py            plotting script
  itg_qwen3_8b_lamp4.csv          ITG (Qwen3-8B) training reward curve
  itg_llama31_8b_lamp4.csv        ITG (LLaMA-3.1-8B) training reward curve
  lamp4_rl_reward_combined.pdf    output figure
outputs/
  qwen3/wo_coldstart/             Qwen3-8B      w/o Offline Cold-Start training logs
  qwen3/wo_curriculum/            Qwen3-8B      w/o Curriculum training logs
  llama/wo_coldstart/             LLaMA-3.1-8B  w/o Offline Cold-Start training logs
  llama/wo_curriculum/            LLaMA-3.1-8B  w/o Curriculum training logs
```

Each `outputs/*/*/` folder contains the ms-swift `logging.jsonl` (one record every 10 steps) and `train.log`. Server paths in the logs have been replaced with `/path/to/`.

## Running

```bash
cd plot
python3 plot_lamp4_reward.py
```

Dependencies: `numpy`, `matplotlib`.

## Setup

All three settings start from the same SFT checkpoint and use GRPO + LoRA for 4430 training steps in total.

| Setting | Description | Reward |
|---|---|---|
| ITG (Ours) | Stage I (steps 1-1740) -> Stage II (steps 1741-4430) | Stage I: Shapley value of the selected cluster; Stage II: ROUGE-L of the generated headline |
| w/o Offline Cold-Start | Skip Stage I and train Stage II directly | ROUGE-L |
| w/o Curriculum | No stages; both rewards are combined in a single run | 0.5 x Shapley + 0.5 x ROUGE-L |

## Plotting details

- The ITG csv files contain EMA-smoothed rewards (`reward_ema` column) and are plotted directly.
- For the ablations, the per-step `reward` is read from `logging.jsonl` and smoothed with the same EMA weight (0.94).
- The vertical dashed line marks the Stage I -> Stage II switch (step 1740).
- The shaded band of each ablation is the rolling standard error of the raw reward (std / sqrt(n), window of 21 log points, about 210 steps, single run). The ITG curves have no band.
