"""Merge a trained LoRA adapter into the base model -> a self-contained model dir.

vLLM's --model needs a full model (config + weights + tokenizer), not a bare
LoRA adapter. This loads the base model, folds the adapter weights in with
PEFT's merge_and_unload(), and saves the result so docker-compose.yml can serve
it (point MODEL_PATH / --out at the output dir; default ./merged-model).

Usage:
    python merge_lora.py                       # outputs/llama-3.2-1b-lora -> ./merged-model
    python merge_lora.py --adapter <dir> --out <dir> --dtype bfloat16
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import config

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def parse_args():
    p = argparse.ArgumentParser(description="Merge a LoRA adapter into the base model.")
    p.add_argument("--base", default=config.MODEL_DIR, help="Base model dir.")
    p.add_argument("--adapter", default=config.OUTPUT_DIR, help="Trained LoRA adapter dir.")
    p.add_argument("--out", default=str(config.ROOT / "merged-model"), help="Output model dir.")
    p.add_argument("--dtype", choices=list(DTYPES), default="bfloat16",
                   help="Save precision (bf16 is a good default for vLLM).")
    return p.parse_args()


def main():
    args = parse_args()

    adapter = Path(args.adapter)
    if not adapter.exists():
        raise SystemExit(f"Adapter not found: {adapter}. Run train.py first.")

    print(f"Loading base model ({args.dtype})...")
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=DTYPES[args.dtype])

    print(f"Applying adapter from {adapter}...")
    model = PeftModel.from_pretrained(model, str(adapter))

    print("Merging adapter weights into the base model...")
    model = model.merge_and_unload()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model -> {out}")
    model.save_pretrained(str(out))

    # The merged dir must also carry the tokenizer so it is self-contained.
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(str(out))

    print(f"Done. Serve it with:  MODEL_PATH={out} docker compose --profile gpu up -d")


if __name__ == "__main__":
    main()
