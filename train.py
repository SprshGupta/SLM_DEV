"""Fine-tune the local Llama 3.2 1B base model with LoRA on CPU.

End-to-end: load tokenizer + model -> attach LoRA adapters -> tokenize data ->
train -> save the adapter. Everything is CPU-only (float32, no CUDA, no
bitsandbytes). Defaults run a short demo in minutes; see config.py / --help to
scale up.

Usage:
    python train.py                         # train on the built-in sample data
    python train.py --data mydata.jsonl     # train on your own data
    python train.py --epochs 3 --max-steps 0   # full epochs (0 = no step cap)
"""

import argparse

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

import config
from data import ensure_sample_data, prepare_dataset


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
    # Base Llama has no pad token; reuse EOS so batches can be padded.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def parse_args():
    p = argparse.ArgumentParser(description="CPU LoRA fine-tuning for Llama 3.2 1B.")
    p.add_argument("--data", default=config.DATA_PATH, help="Path to .jsonl/.json/.csv training data.")
    p.add_argument("--output", default=config.OUTPUT_DIR, help="Where to save the LoRA adapter.")
    p.add_argument("--epochs", type=float, default=config.NUM_EPOCHS, help="Number of training epochs.")
    p.add_argument("--max-steps", type=int, default=config.MAX_STEPS or 0,
                   help="Cap on optimizer steps (0 = no cap, train full epochs).")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(config.SEED)

    tokenizer = load_tokenizer()

    # Auto-create the sample dataset only when using the default path.
    if args.data == config.DATA_PATH:
        ensure_sample_data(args.data)
    splits = prepare_dataset(
        tokenizer, args.data, config.MAX_SEQ_LENGTH, config.VAL_SPLIT, config.SEED
    )

    print("Loading base model (CPU, float32)...")
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_DIR, dtype=torch.float32)
    model.config.use_cache = False  # required when training with gradient updates

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        logging_steps=config.LOGGING_STEPS,
        save_strategy="no",      # we save once at the end
        eval_strategy="no",      # we evaluate once at the end
        use_cpu=True,            # force CPU
        bf16=False,
        fp16=False,
        report_to="none",
        optim="adamw_torch",
        seed=config.SEED,
    )

    # Pads input_ids AND labels per batch (label padding uses -100 = ignored).
    collator = DataCollatorForSeq2Seq(
        tokenizer, model=model, padding=True, label_pad_token_id=-100
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=splits["train"],
        eval_dataset=splits["test"],
        data_collator=collator,
        processing_class=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    metrics = trainer.evaluate()
    print(f"Validation loss: {metrics.get('eval_loss'):.4f}")

    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Done. LoRA adapter saved to {args.output}")
    print("Run `python inference.py` to try it out.")


if __name__ == "__main__":
    main()
