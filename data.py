"""Dataset loading, prompt formatting, and tokenization.

The base model has no chat template, so we format each example with the fixed
PROMPT_TEMPLATE from config.py and tokenize it ourselves. Crucially, we mask the
prompt tokens in the labels (set them to -100) so the loss is computed only on
the model's response - this is standard supervised fine-tuning (SFT) and gives
far better results than training on the whole string.
"""

import json
from pathlib import Path

from datasets import load_dataset

from config import PROMPT_TEMPLATE

# A tiny built-in dataset so `python train.py` works with zero setup.
# Replace with your own data by pointing config.DATA_PATH at another file.
SAMPLE_ROWS = [
    {"instruction": "What is the capital of France?", "output": "The capital of France is Paris."},
    {"instruction": "Solve for x: 2x = 10.", "output": "Dividing both sides by 2 gives x = 5."},
    {"instruction": "Give one tip for writing clean code.", "output": "Use clear, descriptive names so the code explains itself."},
    {"instruction": "Translate 'good morning' into Spanish.", "output": "'Good morning' in Spanish is 'buenos días'."},
    {"instruction": "What is the boiling point of water at sea level in Celsius?", "output": "Water boils at 100 degrees Celsius at sea level."},
    {"instruction": "Name the largest planet in our solar system.", "output": "Jupiter is the largest planet in our solar system."},
    {"instruction": "Convert 10 kilometers to meters.", "output": "10 kilometers equals 10,000 meters."},
    {"instruction": "What does CPU stand for?", "output": "CPU stands for Central Processing Unit."},
    {"instruction": "Write a haiku about the rain.", "output": "Soft rain on the roof\nquiet drumming through the night\nmorning smells of earth."},
    {"instruction": "What is 7 multiplied by 8?", "output": "7 multiplied by 8 is 56."},
    {"instruction": "Suggest a healthy breakfast.", "output": "Oatmeal topped with fruit and a handful of nuts is a healthy breakfast."},
    {"instruction": "Who wrote 'Romeo and Juliet'?", "output": "'Romeo and Juliet' was written by William Shakespeare."},
    {"instruction": "Explain what a function is in programming, briefly.", "output": "A function is a reusable block of code that performs a task and can return a result."},
    {"instruction": "What is the freezing point of water in Fahrenheit?", "output": "Water freezes at 32 degrees Fahrenheit."},
    {"instruction": "Give a synonym for 'happy'.", "output": "A synonym for 'happy' is 'joyful'."},
    {"instruction": "How many continents are there on Earth?", "output": "There are seven continents on Earth."},
]


def ensure_sample_data(path: str) -> str:
    """Create the built-in sample dataset at `path` if it does not exist yet."""
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for row in SAMPLE_ROWS:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Created sample dataset -> {p} ({len(SAMPLE_ROWS)} rows)")
    return path


def load_raw(path: str):
    """Load a local .json/.jsonl/.csv file into a HuggingFace Dataset."""
    ext = Path(path).suffix.lower()
    if ext in (".json", ".jsonl"):
        return load_dataset("json", data_files=path, split="train")
    if ext == ".csv":
        return load_dataset("csv", data_files=path, split="train")
    raise ValueError(f"Unsupported file type '{ext}'. Use .json, .jsonl, or .csv.")


def _field(sample: dict, *names: str) -> str:
    """Return the first present, non-empty field among `names`."""
    for n in names:
        val = sample.get(n)
        if val:
            return str(val)
    return ""


def build_tokenize_fn(tokenizer, max_seq_length: int):
    """Return a map() function that turns one row into tokenized training tensors."""

    def tokenize(sample: dict) -> dict:
        instruction = _field(sample, "instruction", "prompt")
        response = _field(sample, "output", "response")

        prompt_text = PROMPT_TEMPLATE.format(instruction=instruction)
        # Prompt gets the BOS token; response is appended without special tokens,
        # then we add EOS so the model learns where to stop.
        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        response_ids = response_ids + [tokenizer.eos_token_id]

        input_ids = (prompt_ids + response_ids)[:max_seq_length]
        # -100 tells the loss to ignore the prompt tokens (train on response only).
        labels = ([-100] * len(prompt_ids) + response_ids)[:max_seq_length]

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    return tokenize


def prepare_dataset(tokenizer, data_path: str, max_seq_length: int,
                    val_split: float, seed: int):
    """Load, tokenize, and split a dataset into train/validation sets."""
    raw = load_raw(data_path)
    tokenized = raw.map(
        build_tokenize_fn(tokenizer, max_seq_length),
        remove_columns=raw.column_names,
        desc="Tokenizing",
    )
    # Keep only rows that have at least one supervised (non-masked) label, so a
    # fully-truncated response can't produce a NaN-loss step (matters at batch=1).
    tokenized = tokenized.filter(
        lambda x: len(x["input_ids"]) > 0 and any(label != -100 for label in x["labels"])
    )
    splits = tokenized.train_test_split(test_size=val_split, seed=seed)
    print(f"Train samples: {len(splits['train'])} | Validation samples: {len(splits['test'])}")
    return splits
