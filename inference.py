"""Run the fine-tuned model (base model + trained LoRA adapter) on CPU.

Uses the SAME prompt template as training, which is what lets the adapter help.

Usage:
    python inference.py                                  # interactive chat loop
    python inference.py --prompt "Name a large planet."  # one-shot
    python inference.py --base-only                       # skip adapter (compare)
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from config import PROMPT_TEMPLATE


def load_model(adapter_dir: str, use_base_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model (CPU, float32)...")
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_DIR, dtype=torch.float32)

    if not use_base_only:
        if Path(adapter_dir).exists():
            print(f"Applying LoRA adapter from {adapter_dir}...")
            model = PeftModel.from_pretrained(model, adapter_dir)
        else:
            print(f"No adapter at {adapter_dir}; using the base model. "
                  "Run `python train.py` first to fine-tune.")

    model.eval()
    return model, tokenizer


def generate(model, tokenizer, instruction: str, max_new_tokens: int = 128) -> str:
    prompt = PROMPT_TEMPLATE.format(instruction=instruction)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy = deterministic, easiest to judge
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    # Decode only the newly generated tokens (skip the prompt).
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_args():
    p = argparse.ArgumentParser(description="Run the fine-tuned Llama 3.2 1B on CPU.")
    p.add_argument("--prompt", default=None, help="Single instruction; omit for interactive mode.")
    p.add_argument("--adapter", default=config.OUTPUT_DIR, help="LoRA adapter directory.")
    p.add_argument("--base-only", action="store_true", help="Use the base model without the adapter.")
    p.add_argument("--max-new-tokens", type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()
    model, tokenizer = load_model(args.adapter, use_base_only=args.base_only)

    if args.prompt is not None:
        print("\n" + generate(model, tokenizer, args.prompt, args.max_new_tokens))
        return

    print("\nInteractive mode. Type an instruction (empty line or Ctrl+C to quit).")
    while True:
        try:
            instruction = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not instruction:
            break
        print(generate(model, tokenizer, instruction, args.max_new_tokens))


if __name__ == "__main__":
    main()
