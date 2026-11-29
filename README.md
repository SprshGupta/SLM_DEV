# LLM Fine-Tuning: Fine-tune and Serve a Small Language Model

Fine-tune a local Llama 3.2 1B base model with LoRA on CPU, merge the adapter, and serve it as an OpenAI-compatible API with vLLM.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.x-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-4B8BBE)
![vLLM](https://img.shields.io/badge/Serving-vLLM-5A2DAA)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Tech Stack](#tech-stack)
4. [Architecture](#architecture)
5. [Directory Structure](#directory-structure)
6. [File Reference](#file-reference)
7. [Getting Started](#getting-started)
8. [How to Run](#how-to-run)
9. [Usage / API Reference](#usage--api-reference)
10. [Configuration](#configuration)
11. [Deployment](#deployment)
12. [Troubleshooting / Notes](#troubleshooting--notes)
13. [Credits](#credits)

## Overview

Small, domain-specific language models are often enough for FAQ answering, internal Q&A or narrow assistants, and they can be trained and hosted cheaply. This project is a compact, config-driven pipeline for doing exactly that:

1. **Fine-tune** a local Llama 3.2 1B *base* model on your instruction/response data with LoRA. Training is CPU-only by design (float32, no CUDA or bitsandbytes), which is practical because LoRA trains only a small fraction of the weights.
2. **Check** the result locally with an inference script.
3. **Merge** the adapter into the base model to get a self-contained model directory.
4. **Serve** it with vLLM through Docker Compose, on GPU or CPU, as an OpenAI-compatible endpoint.

It is for developers who want a minimal, readable reference for supervised fine-tuning and serving, without a GPU requirement for training. An optional Claude Code skill in `.claude/skills/aws-finetune-serve/` documents the same flow on AWS managed services.

## Key Features

- **CPU-only LoRA fine-tuning**: float32, `use_cpu=True`, no mixed precision; LoRA on the attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- **Prompt-masked SFT**: prompt tokens are labelled `-100`, so the loss is computed on the response only; EOS is appended so the model learns to stop.
- **Base-model prompt template**: the base model has no chat template, so a fixed Alpaca-style `PROMPT_TEMPLATE` is shared by training, inference and serving.
- **Flexible input data**: `.jsonl`, `.json` or `.csv` with `instruction`/`output` or `prompt`/`response` fields. A 16-row sample dataset is created automatically.
- **Robust data handling**: rows with no supervised tokens after truncation are dropped to avoid NaN-loss steps.
- **Adapter merge**: `merge_lora.py` folds the adapter into the base model (`merge_and_unload()`) and saves weights plus tokenizer in bf16, fp16 or fp32.
- **vLLM serving**: `docker-compose.yml` provides `gpu` and `cpu` profiles with health checks, both exposing the OpenAI API on port 8000.
- **Single config file**: all paths and hyper-parameters live in `config.py`; paths are resolved relative to the file so scripts run from any directory.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Model | Llama 3.2 1B (base), loaded from a local folder |
| Training | PyTorch, Hugging Face Transformers 5.x `Trainer`, PEFT (LoRA), Accelerate |
| Data | Hugging Face Datasets, JSONL / JSON / CSV |
| Weights format | safetensors |
| Serving | vLLM OpenAI-compatible server (`vllm/vllm-openai`, `vllm/vllm-openai-cpu`) |
| Orchestration | Docker Compose (profiles `gpu`, `cpu`) |
| Optional cloud path | AWS S3, SageMaker JumpStart or Bedrock, Step Functions, API Gateway (skill documentation only) |

## Architecture

```mermaid
flowchart LR
    D[data/sample.jsonl<br/>or your .jsonl/.json/.csv] -->|data.py<br/>template, tokenize, mask| T[train.py]
    B[llama-3.2-1B/<br/>local base model] --> T
    T -->|LoRA adapter| A[outputs/llama-3.2-1b-lora/]
    A --> I[inference.py<br/>local sanity check]
    B --> I
    A -->|merge_lora.py| M[merged-model/]
    B --> M
    M -->|docker compose<br/>--profile gpu or cpu| V[vLLM<br/>OpenAI API :8000]
    C[config.py] -.-> T
    C -.-> I
    C -.-> M
```

- `data.py` loads the dataset, formats each row with `PROMPT_TEMPLATE`, tokenizes prompt and response separately, masks prompt tokens, filters unusable rows and makes a train/validation split.
- `train.py` loads tokenizer (EOS reused as pad token) and model, attaches LoRA, trains with `Trainer`, reports validation loss and saves only the adapter.
- `inference.py` loads base + adapter and generates greedily with the same template.
- `merge_lora.py` produces a standalone model directory, because vLLM's `--model` cannot take a bare adapter.
- vLLM mounts the merged directory read-only and serves it with `HF_HUB_OFFLINE=1`.

## Directory Structure

```
llm-finetuning/
├── config.py                 # single source of truth: paths, LoRA + training hyper-params, PROMPT_TEMPLATE
├── data.py                   # dataset loading, prompt formatting, tokenization, label masking, sample-data creation
├── train.py                  # ▶ LoRA fine-tuning on CPU; saves the adapter to outputs/
├── inference.py              # ▶ local generation with base + adapter (one-shot or interactive)
├── merge_lora.py             # ▶ merges the adapter into the base model -> merged-model/
├── docker-compose.yml        # ▶ vLLM serving, profiles "gpu" and "cpu", port 8000
├── .env.example              # template for serving settings used by docker-compose
├── requirements.txt          # torch, transformers 5.x, datasets, accelerate, peft, safetensors
├── CLAUDE.md                 # notes and invariants for Claude Code
├── data/
│   └── sample.jsonl          # 16-row built-in instruction/response dataset
└── .claude/skills/aws-finetune-serve/   # optional AWS managed-services playbook (Claude Code skill)
    ├── SKILL.md              # workflow: S3 -> convert -> SageMaker/Bedrock fine-tune -> endpoint -> API Gateway
    ├── references/           # architecture.md, sagemaker-path.md, bedrock-path.md, data-format.md
    ├── scripts/
    │   └── convert_to_jsonl.py   # stdlib-only converter from raw CSV/JSON/text to training JSONL
    └── assets/
        ├── iam/              # IAM trust/execution policy templates (placeholders only) + README
        └── stepfunctions/
            └── pipeline.asl.json # Step Functions state machine: convert -> train -> notify
```

Not committed (gitignored): `llama-3.2-1B/` (base model), `outputs/` (adapters), `merged-model/`, `.env`, `.venv/`, `__pycache__/`.

## File Reference

| File | Purpose | How / when to run |
| --- | --- | --- |
| ▶ `train.py` | Fine-tune with LoRA and save the adapter | `python train.py [--data FILE] [--output DIR] [--epochs N] [--max-steps N]` |
| ▶ `inference.py` | Try the fine-tuned model locally | `python inference.py [--prompt TEXT] [--adapter DIR] [--base-only] [--max-new-tokens N]` |
| ▶ `merge_lora.py` | Build a self-contained model for serving | `python merge_lora.py [--base DIR] [--adapter DIR] [--out DIR] [--dtype bfloat16\|float16\|float32]` |
| ▶ `docker-compose.yml` | Serve the merged model with vLLM | `docker compose --profile gpu up -d` or `docker compose --profile cpu up -d` |
| ▶ `.claude/skills/aws-finetune-serve/scripts/convert_to_jsonl.py` | Convert raw data to training JSONL | `python .claude/skills/aws-finetune-serve/scripts/convert_to_jsonl.py --help` |
| `config.py` | All paths and hyper-parameters | Edit before training |
| `data.py` | Data pipeline | Imported by `train.py` |
| `.env.example` | Serving configuration template | `cp .env.example .env`, then edit |
| `data/sample.jsonl` | Demo dataset | Used automatically when `--data` is not given |

## Getting Started

### Prerequisites

- Python 3.10 or newer (tested with 3.10)
- About 8 GB of free RAM for CPU training of the 1B model
- Docker with Compose v2 for serving; NVIDIA GPU + NVIDIA Container Toolkit for the `gpu` profile
- Access to the Llama 3.2 1B **base** weights (subject to Meta's Llama 3.2 license)

### Clone and install

```bash
git clone https://github.com/SprshGupta/llm-finetuning.git
cd llm-finetuning
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If pip pulls a CUDA build of torch on a CPU-only machine, install the CPU wheel first:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Versions verified by the author: torch 2.6.0, transformers 5.20.2, datasets 5.1.0, accelerate 1.15.0, peft 0.21.2, safetensors 0.8.0.

### Base model download

Place the Hugging Face format model in `llama-3.2-1B/` at the repo root (it must contain `config.json`, `model.safetensors` and the tokenizer files). For example, after accepting the license on Hugging Face:

```bash
huggingface-cli download meta-llama/Llama-3.2-1B --local-dir llama-3.2-1B
```

### Environment setup (serving only)

```bash
cp .env.example .env
```

| Variable | Required | Description |
| --- | --- | --- |
| `MODEL_PATH` | No (default `./merged-model`) | Host path to the self-contained merged model directory |
| `SERVED_NAME` | No (default `finetuned`) | Model name clients pass in the `model` field |
| `PORT` | No (default `8000`) | Host port for the API; the container always listens on 8000 |
| `MAX_MODEL_LEN` | No (default `4096`) | Maximum context length; lower it to reduce memory |
| `DTYPE` | No (`auto` on GPU, `bfloat16` on CPU) | Override the serving dtype, e.g. `float32` on CPUs without bf16 |
| `VLLM_CPU_KVCACHE_SPACE` | No (default `4`) | KV cache size in GiB for the CPU profile |

Training and inference scripts need no environment variables.

## How to Run

### 1. Fine-tune (`train.py`)

```bash
python train.py                      # built-in sample data, capped at MAX_STEPS=30
python train.py --max-steps 3        # quick smoke test (each CPU step takes ~30-40 s)
python train.py --data path/to/data.jsonl --epochs 3 --max-steps 0   # full run, 0 = no step cap
```

The adapter and tokenizer are saved to `outputs/llama-3.2-1b-lora/`, and the validation loss is printed at the end.

### 2. Test locally (`inference.py`)

```bash
python inference.py --prompt "What is the capital of France?"
python inference.py                  # interactive loop; empty line or Ctrl+C to quit
python inference.py --base-only      # compare against the untrained base model
```

### 3. Merge (`merge_lora.py`)

```bash
python merge_lora.py                 # outputs/llama-3.2-1b-lora + llama-3.2-1B -> ./merged-model (bf16)
python merge_lora.py --dtype float32 --out ./merged-model-fp32
```

### 4. Serve (`docker-compose.yml`)

```bash
cp .env.example .env
docker compose --profile gpu up -d   # NVIDIA GPU
docker compose --profile cpu up -d   # CPU (x86_64 image)
docker compose --profile gpu logs -f # follow startup; model loading can take minutes
docker compose --profile gpu down
```

### Tests

There is no automated test suite. Verification is done by running the scripts; `python train.py --max-steps 3` followed by `python inference.py --prompt "..."` is the quickest end-to-end check.

## Usage / API Reference

vLLM exposes the standard OpenAI-compatible API on `http://localhost:${PORT:-8000}`:

| Method | Path | Description |
| --- | --- | --- |
| POST | `/v1/completions` | Text completion (use this; the merged model has no chat template) |
| GET | `/v1/models` | List served models (returns `SERVED_NAME`) |
| GET | `/health` | Health check used by the compose healthcheck |

The prompt must use the same template as training:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "finetuned",
        "prompt": "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nWhat is the capital of France?\n\n### Response:\n",
        "max_tokens": 128,
        "temperature": 0
      }'
```

Response (abridged, standard OpenAI completion format):

```json
{
  "object": "text_completion",
  "model": "finetuned",
  "choices": [{ "index": 0, "text": "...", "finish_reason": "stop" }],
  "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
}
```

Training data format (one JSON object per line; `prompt`/`response` also accepted):

```jsonl
{"instruction": "Summarize our refund policy.", "output": "Refunds are accepted within 30 days of purchase."}
```

## Configuration

`config.py`:

| Setting | Default | Notes |
| --- | --- | --- |
| `MODEL_DIR` | `./llama-3.2-1B` | Local base model folder |
| `OUTPUT_DIR` | `./outputs/llama-3.2-1b-lora` | Where the adapter is saved |
| `DATA_PATH` | `./data/sample.jsonl` | Default training file (auto-created) |
| `MAX_SEQ_LENGTH` | `512` | Tokens per example |
| `VAL_SPLIT` | `0.1` | Validation fraction |
| `SEED` | `42` | Random seed |
| `LORA_R` / `LORA_ALPHA` / `LORA_DROPOUT` | `8` / `16` / `0.05` | LoRA settings |
| `LORA_TARGET_MODULES` | `q_proj, k_proj, v_proj, o_proj` | Layers adapted |
| `LEARNING_RATE` | `2e-4` | |
| `NUM_EPOCHS` | `3` | Used when the step cap is disabled |
| `BATCH_SIZE` / `GRAD_ACCUM` | `1` / `8` | Effective batch size 8 |
| `LOGGING_STEPS` | `5` | |
| `MAX_STEPS` | `30` | Demo cap; pass `--max-steps 0` or set `None` for full epochs |
| `PROMPT_TEMPLATE` | Alpaca-style | Must match between training and serving |

`docker-compose.yml` reads the variables listed in [Environment setup](#environment-setup-serving-only). To serve base model + adapter without merging, set the positional model path to the base model and uncomment the `--enable-lora` / `--lora-modules` lines.

## Deployment

- **Docker Compose**: `docker-compose.yml` is the deployment artifact. Both profiles mount the model read-only, use a named `hf-cache` volume, restart `unless-stopped`, and define health checks (5 min start period on GPU, 10 min on CPU). The CPU profile sets `shm_size: 4gb`, `SYS_NICE` and `seccomp=unconfined` as recommended by vLLM.
- **AWS (optional, documentation only)**: `.claude/skills/aws-finetune-serve/` describes an AWS-managed variant (S3 ingest, Lambda conversion, SageMaker JumpStart or Bedrock fine-tuning, serverless or real-time endpoint behind API Gateway) with IAM templates and a Step Functions definition. Nothing in it is wired into the local pipeline.
- There is no Kubernetes or CI configuration.

## Troubleshooting / Notes

- **Slow training**: CPU training of a 1B model takes tens of seconds per step; that is why `MAX_STEPS=30` is the default.
- **Transformers 4.x errors**: the code uses 5.x APIs (`dtype=`, `eval_strategy`, `Trainer(processing_class=...)`, `use_cpu`). Upgrade Transformers rather than editing the code.
- **Model not found**: make sure `llama-3.2-1B/` exists at the repo root with `config.json`, weights and tokenizer files.
- **`No adapter at ...`**: `inference.py` falls back to the base model; run `train.py` first.
- **Poor answers from the API**: send the full `PROMPT_TEMPLATE`-formatted prompt to `/v1/completions`; `/v1/chat/completions` will not match the training format.
- **Ignored fields**: `data.py` uses only instruction and response; any `input`/context column is ignored.
- **ARM hosts**: change the CPU image tag to `latest-arm64` in `docker-compose.yml`.
- **CPU fp16**: avoid `float16` on CPU; `bfloat16` (default) or `float32` are stable.

## Credits

- [Meta Llama 3.2](https://www.llama.com/) base model (used under its own license; weights are not included).
- [Hugging Face Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [Datasets](https://github.com/huggingface/datasets).
- [vLLM](https://github.com/vllm-project/vllm) for serving.

No LICENSE file is included in this repository.
