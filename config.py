"""Central configuration for the fine-tuning pipeline.

Everything tunable lives here so there is exactly one place to change paths or
hyper-parameters. Paths are resolved relative to this file, so the scripts work
no matter which directory you run them from.
"""

from pathlib import Path

# Project root = the folder this file lives in.
ROOT = Path(__file__).resolve().parent

# --- Model ----------------------------------------------------------------
# Local base model (Llama 3.2 1B *base* - it has no chat template, so we define
# our own prompt format below instead of calling tokenizer.apply_chat_template).
MODEL_DIR = str(ROOT / "llama-3.2-1B")

# Where the trained LoRA adapter is saved (NOT the full model - just the small
# adapter weights, a few MB).
OUTPUT_DIR = str(ROOT / "outputs" / "llama-3.2-1b-lora")

# --- Data -----------------------------------------------------------------
DATA_DIR = ROOT / "data"
# Default training file. A small sample is auto-created here on first run so the
# pipeline works out of the box. Point this at your own .jsonl/.json/.csv to
# train on real data (expected columns: "instruction" + "output", or
# "prompt" + "response").
DATA_PATH = str(DATA_DIR / "sample.jsonl")

MAX_SEQ_LENGTH = 512   # tokens per example (longer = more RAM + slower on CPU)
VAL_SPLIT = 0.1        # fraction held out for validation
SEED = 42

# --- LoRA (parameter-efficient fine-tuning) -------------------------------
# LoRA freezes the base model and trains tiny adapters, which is what makes
# fine-tuning a 1B model feasible on CPU.
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # attention projections

# --- Training (CPU-friendly defaults) -------------------------------------
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
BATCH_SIZE = 1          # per-step examples; keep at 1 on CPU to limit RAM
GRAD_ACCUM = 8          # effective batch size = BATCH_SIZE * GRAD_ACCUM
LOGGING_STEPS = 5

# Hard cap on optimizer steps. CPU training is slow, so the default does a short
# demo run that finishes in minutes. Set to None to train full NUM_EPOCHS.
MAX_STEPS = 30

# --- Prompt format --------------------------------------------------------
# Base model => we define a fixed template. The SAME template is used for both
# training and inference; keeping them identical is what makes the model learn.
PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)
