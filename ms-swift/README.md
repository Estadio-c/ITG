# ms-swift (trimmed copy for ITG)

This directory holds the [ms-swift](https://github.com/modelscope/ms-swift) training framework (version `3.8.0.dev0`) that ITG uses for SFT and GRPO training. It is licensed under Apache 2.0 (see `LICENSE`).

To keep it small, parts that ITG does not use were removed:

- Repository extras: `examples/`, `docs/`, `tests/`, `asset/`, `scripts/`
- `swift/ui/` (web UI) and `swift/cli/web_ui.py`
- `swift/megatron/` (Megatron backend) and `swift/cli/_megatron/`
- `swift/llm/app/` (Gradio demo) and `swift/cli/app.py`
- `swift/llm/sampling/` (data sampling) and `swift/cli/sample.py`

The matching entries were removed from `swift/cli/main.py`, `swift/llm/__init__.py`, and `setup.py`. Everything else is unchanged. The `swift sft` and `swift rlhf` (GRPO, LoRA, vLLM colocate, DeepSpeed) code paths that ITG uses are complete.

The ITG two-turn GRPO plugin (multi-turn scheduler + reward functions) is not part of this package. It lives in `../plugin/two_stage_grpo.py` and is loaded at runtime with `--external_plugins`.

## Install

```bash
cd ms-swift
pip install -e .
```
