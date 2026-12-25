# ITG: Identify Then Generate

Code for **"Identify Then Generate: Curriculum Reinforcement Learning with Preference Utility Gain for Personalized Text Generation"**, evaluated on LaMP-4 / LaMP-5 / LaMP-7.

<p align="center">
  <img src="assets/framework.png" width="100%">
</p>

The model first **identifies** the most useful preference unit(s) from the user's history, then **generates** the answer using them. Training runs in three steps on Qwen3-8B with LoRA:

```
SFT ──► RL Stage I (learn to identify) ──► RL Stage II (identify + generate) ──► inference & evaluation
```

## Training Logs and Reward Curves

`ITG-FIGURES/` contains the RL training logs and the plotting script for the LaMP-4 reward-curve figure in the paper (ITG vs. the *w/o Offline Cold-Start* and *w/o Curriculum* ablations, on Qwen3-8B and LLaMA-3.1-8B).

```
ITG-FIGURES/
├── plot/
│   ├── plot_lamp4_reward.py        # plotting script
│   ├── itg_qwen3_8b_lamp4.csv      # ITG reward curve (Qwen3-8B, EMA-smoothed)
│   ├── itg_llama31_8b_lamp4.csv    # ITG reward curve (LLaMA-3.1-8B, EMA-smoothed)
│   └── lamp4_rl_reward_combined.pdf
└── outputs/{qwen3,llama}/{wo_coldstart,wo_curriculum}/
    ├── logging.jsonl               # ms-swift training log (one record every 10 steps)
    └── train.log                   # full console log, including all training arguments
```

To regenerate the figure (requires `numpy` and `matplotlib`):

```bash
cd ITG-FIGURES/plot && python plot_lamp4_reward.py
```

All runs start from the same SFT checkpoint (`checkpoint-270`) and train for 4430 GRPO steps with LoRA. See [`ITG-FIGURES/README.md`](ITG-FIGURES/README.md) for the setup of each variant and how the curves are smoothed. Server paths in the logs have been replaced with `/path/to/`; nothing else in the logs has been changed.

## 1. Installation

Install ms-swift first. All training scripts call the `swift` command, which comes from this package.

```bash
conda create -n itg python=3.10 -y && conda activate itg

cd ms-swift && pip install -e . && cd ..              # training framework (bundled, trimmed ms-swift 3.8.0.dev0)
pip install vllm==0.8.5 deepspeed                    # rollout / distributed backends
pip install evaluate rouge_chinese jieba nltk scikit-learn   # evaluation
```

Tested with: Python 3.10, torch 2.6.0, transformers 4.56.2, trl 0.20.0, peft 0.17.1, vllm 0.8.5, deepspeed 0.18.7.

The two-turn GRPO plugin (`plugin/two_stage_grpo.py`) needs no installation. The RL scripts load it automatically with `--external_plugins`.

Before running, set the base model path (default `/data/opensource_model/Qwen3-8B/`) in the scripts under `script-*/` and `infer-two/`.

## 2. Data

Download the preprocessed data, which covers LaMP-4 (news headlines), LaMP-5 (scholarly titles), and LaMP-7 (tweet paraphrasing). Preference units and their utility gains are already computed.

**Download:** [ITG_data.zip (Google Drive)](https://drive.google.com/file/d/1Ky8aamUDnPOXeve1tLSpffYfhwwr-voM/view?usp=drive_link) (~102 MB zipped, ~400 MB unzipped)

Unzip it in the repo root, next to `01_prepare_sft_rl.sh`:

```bash
cd ITG
unzip ITG_data.zip
```

This produces the following layout. The folder and file names must stay exactly as shown:

```
ITG/
├── LaMP_4_time/
│   └── gain/
│       ├── train_gain.jsonl   # training queries + candidate units + per-unit gains
│       └── dev_units.jsonl    # test users: units + queries (no gains)
├── LaMP_5_time/
│   └── gain/
│       ├── train_gain.jsonl
│       └── dev_units.jsonl
└── LaMP_7_time/
    └── gain/
        ├── train_gain.jsonl
        └── dev_units.jsonl
```

If you delete a task folder, Step 1 below just skips that task.

## 3. Running

The commands below use LaMP-4. For the other tasks, replace `4` with `5` or `7`.

### Step 1: Prepare data

```bash
./01_prepare_sft_rl.sh
```

This script reads the downloaded `LaMP_*_time/gain/` files and writes the training and test files into each task folder:

```
LaMP_4_time/formatted/
├── train_sft.jsonl     # used by Step 2 SFT         (script-sft/)
├── train_rl.jsonl      # used by Step 2 RL I and II (script-rl-one/, script-rl-two/)
├── dev.jsonl           # used by Step 3 inference   (infer-two/)
└── shuffle_map.json    # unit-index shuffle mapping shared by train and dev
```

All later scripts read from `LaMP_*_time/formatted/` through relative paths, so you don't need to configure any data paths.

> **Note on candidate units.** In Stage 1 the model outputs a single unit ID, but each candidate unit is already a combination of one or more elementary preference units. There are too many possible combinations to enumerate, so a subset of combinations is sampled, and each sampled combination is scored by its own utility gain. Choosing one ID therefore means choosing a combination of units. See the docstring of `prepare_two_stage.py`.

### Step 2: Train

```bash
cd script-sft          && bash tran_sft_lamp4.sh   # SFT         -> checkpoint/checkpoint-lamp4/
cd script-rl-one       && bash train_rl_lamp4.sh   # RL Stage I  -> checkpoint-rl1-phase1/checkpoint-lamp4/
cd script-rl-two/lamp4 && bash train_rl_lamp4.sh   # RL Stage II -> checkpoint-rl2-phase2/checkpoint-lamp4/
```

Each stage starts from a fixed checkpoint of the previous stage. The same checkpoints are used for all three tasks:

| Stage | Initialised from | Set in |
|---|---|---|
| RL Stage I | SFT `checkpoint-270` | `SFT_CHECKPOINT` in `script-rl-one/train_rl_lamp4.sh` |
| RL Stage II | RL Stage I `checkpoint-1740` | `PHASE1_CHECKPOINT` in `script-rl-two/lamp4/train_rl_lamp4.sh` |

The final model is the last checkpoint of RL Stage II. The test set is not used to choose any of these checkpoints.

### Step 3: Inference and evaluation

```bash
cd infer-two/lamp4
bash lamp4-infer-sft.sh         # SFT         checkpoint-270
bash lamp4-infer-one-stage.sh   # RL Stage I  checkpoint-1740
bash lamp4-infer-two_stage.sh   # RL Stage II final checkpoint (final results)
```

Each script runs two-stage inference with vLLM (identify, then generate) on `dev.jsonl` for **one** checkpoint (the `CHECKPOINT` variable at the top of the script) and then evaluates it. The Stage II script leaves `CHECKPOINT` empty, so it picks the last checkpoint saved in `checkpoint-rl2-phase2/checkpoint-lamp4/`. Set `CUDA_DEVICE` at the top of the script.

### One-command pipelines (optional)

```bash
bash Pipeline/run_lamp4.sh          # SFT -> RL Stage I -> inference
bash Pipeline/run_lamp4_stage2.sh   # RL Stage II -> inference
bash Pipeline/run_lamp7.sh          # LaMP-7: everything in one run
```

The pipelines automatically pick GPUs with more than 43 GB of free memory.

## 4. Viewing Results

Results are written under `generate-two/`:

| File | Content |
|---|---|
| `generate-two/log/LaMP_4_time/LaMP_4_time_checkpoint-lamp4_{sft,stage1,stage2}.log` | Metrics of the evaluated checkpoint |
| `generate-two/json/LaMP_4_time/*.jsonl` | Per-sample predictions (`sft-*`, `rl1-*`, `rl2-*`) |

Each log prints three example predictions and then the scores:

- **LaMP-4 / 5 / 7:** `ROUGE-1`, `ROUGE-L` (these are the metrics reported in the paper), plus `ROUGE-2` and `BLEU-4`

To print the main scores:

```bash
grep -E "ROUGE-1|ROUGE-L" \
    generate-two/log/LaMP_4_time/LaMP_4_time_checkpoint-lamp4_stage2.log
```

Each line of a prediction file has the following fields:

```json
{"ground_truth": "...", "generated": "...", "stage1_output": "<identified unit indices>", "selected_cluster": "..."}
```

To re-evaluate a single prediction file:

```bash
python infer-two/evaluate_results.py --task LaMP_4_time \
    --result_file generate-two/json/LaMP_4_time/rl2-checkpoint-<final_step>.jsonl \
    --output_file per_sample_scores.json     # optional: per-sample scores
```

## Directory Layout

```
ITG/
├── 01_prepare_sft_rl.sh       # data preparation entry
├── prepare_two_stage.py       # data conversion logic
├── convert_all_to_sft.py      # per-task prompt formatting
├── ms-swift/                  # training framework (install first)
├── plugin/two_stage_grpo.py    # two-turn GRPO plugin (scheduler + rewards)
├── script-sft/                # SFT training
├── script-rl-one/             # RL Stage I
├── script-rl-two/             # RL Stage II
├── infer-two/                 # inference + evaluation
├── metrics/                   # LaMP metrics
├── Pipeline/                  # one-command pipelines
├── ITG-FIGURES/               # training logs + reward-curve plotting
└── LaMP_{4,5,7}_time/         # data: gain/ (downloaded), formatted/ (generated by Step 1)
```
