# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A CPU-only LoRA fine-tuning pipeline for a **local, base** Llama 3.2 1B model
(folder `llama-3.2-1B/`, not committed), plus vLLM serving. Flow:
`train.py` → LoRA adapter in `outputs/` → `merge_lora.py` → `merged-model/` → `docker compose`
serves it as an OpenAI-compatible API on `:8000`. `inference.py` is a local sanity check
(base + adapter, no merge needed).

There is no test suite, linter, or build step — verification means running the scripts.

## Commands

```bash
pip install -r requirements.txt   # CPU deps only (no bitsandbytes/CUDA)

python train.py                   # fine-tune on built-in sample data -> outputs/llama-3.2-1b-lora/
python train.py --data x.jsonl --max-steps 0 --epochs 3   # real run on custom data, no step cap
python inference.py --prompt "..."   # one-shot;  no --prompt = interactive loop
python inference.py --base-only      # compare against the untrained base model

python merge_lora.py                 # adapter + base -> ./merged-model (bf16 by default; --dtype)
cp .env.example .env                 # MODEL_PATH, SERVED_NAME, PORT, MAX_MODEL_LEN, ...
docker compose --profile gpu up -d   # or --profile cpu (image is x86_64; use latest-arm64 on ARM)
```

A quick CPU smoke test: `python train.py --max-steps 3` (each step is ~30-40s on CPU).

## Architecture

Config-driven. `config.py` is the single source of truth for all paths and
hyper-parameters; `data.py` and every script import from it.

- **`config.py`** — paths (resolved relative to the file, so scripts run from any CWD),
  LoRA/training hyper-params, and `PROMPT_TEMPLATE`.
- **`data.py`** — `ensure_sample_data()` writes `data/sample.jsonl` on first run;
  `prepare_dataset()` loads → formats with `PROMPT_TEMPLATE` → tokenizes → train/val split.
- **`train.py`** — loads tokenizer + model, attaches LoRA, trains with HF `Trainer`, saves adapter.
- **`inference.py`** — loads base model, applies the PEFT adapter from `outputs/`, generates.
- **`merge_lora.py`** — `merge_and_unload()` and saves a self-contained model dir (weights +
  tokenizer). vLLM's `--model` can't take a bare adapter; the alternative is the commented
  `--enable-lora` lines in `docker-compose.yml`.
- **`.claude/skills/aws-finetune-serve/`** — a separate path that deploys on AWS managed services
  (S3 → convert → SageMaker/Bedrock → API Gateway). Its `scripts/convert_to_jsonl.py` is
  stdlib-only and its `--format sagemaker` output matches `data.py`'s input schema. The skill's
  guardrails apply: read-only AWS calls only, unless the user confirms a step that costs money.

## Critical facts (do not regress these)

- **The model is BASE, not Instruct, and has no chat template.** Never call
  `tokenizer.apply_chat_template` — it will fail. Formatting goes through `PROMPT_TEMPLATE`,
  and the **same template must be used in training and inference**.
- **No pad token.** Both scripts set `tokenizer.pad_token = tokenizer.eos_token`. Preserve this.
- **CPU-only by design.** Model loads as `dtype=torch.float32`; `TrainingArguments(use_cpu=True)`,
  `bf16=False`, `fp16=False`. Do not reintroduce `device_map="auto"`, bf16, or bitsandbytes.
- **Data schema:** `instruction`+`output` or `prompt`+`response` (`.jsonl`/`.json`/`.csv`).
  `data.py` ignores any `input`/context field, even though the AWS converter emits one.
  `data/sample.jsonl` is created automatically only when `--data` is left at the default.
- **Serving uses the same prompt format.** The merged model has no chat template, so clients
  should call `/v1/completions` with the `PROMPT_TEMPLATE`-formatted prompt, not
  `/v1/chat/completions`. The `"Q: ...\nA:"` curl examples in the README and compose file don't
  match the training template.
- **Prompt-masked labels.** In `data.py`, prompt tokens are set to `-100` so loss is on the
  response only. EOS is appended to the response so the model learns to stop.
- **Bleeding-edge library APIs** (`transformers 5.x`): use `eval_strategy` (not
  `evaluation_strategy`), `use_cpu` (not `no_cuda`), `Trainer(processing_class=...)` (not
  `tokenizer=`), and `from_pretrained(dtype=...)` (not `torch_dtype=`). `trl` is intentionally
  not used — plain `Trainer` is more stable across versions.
- `MAX_STEPS = 30` in `config.py` caps every run by default; pass `--max-steps 0` for full epochs.
- `outputs/`, `merged-model/`, `llama-3.2-1B/`, and `.env` are gitignored.
```
