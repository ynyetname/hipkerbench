"""Fine-tune the base model with LoRA on the SFT dataset."""
from __future__ import annotations
import argparse
import math
import json
from dataclasses import dataclass
from pathlib import Path

from config import MODEL, SFT_DIR, detect_profile, ensure_dirs, supports_bf16
from sft_data import SFTExample, load as load_sft

IGNORE_INDEX = -100      

@dataclass
class TrainConfig:
    output_dir: Path
    base_model: str = MODEL.base_model
    epochs: int = MODEL.num_epochs
    learning_rate: float = MODEL.learning_rate
    batch_size: int = MODEL.per_device_batch_size
    grad_accum: int = MODEL.grad_accum_steps
    max_seq_length: int = MODEL.max_seq_length
    lora_r: int = MODEL.lora_r
    lora_alpha: int = MODEL.lora_alpha
    lora_dropout: float = MODEL.lora_dropout
    seed: int = 0

def build_tokenized(examples: list[SFTExample], tokenizer, max_len: int) -> list[dict]:
    """Tokenize with the prompt masked out of the loss.

    Built by tokenizing the prompt alone, then the full conversation, and
    masking the first N labels. Doing it by string search would break the moment
    a chat template inserted a token that does not appear literally in the text.
    """
    out: list[dict] = []
    n_truncated = 0

    for ex in examples:
        prompt_text = tokenizer.apply_chat_template(
            ex.messages, tokenize=False, add_generation_prompt=True
        )
        full_text = prompt_text + ex.completion + tokenizer.eos_token

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > max_len:
            # Truncating the head would cut the task description; truncating the
            # tail would cut the kernel we are trying to learn. Drop it instead
            # and report how many, so the loss is never computed on half a kernel.
            n_truncated += 1
            continue

        labels = list(full_ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = IGNORE_INDEX

        if all(x == IGNORE_INDEX for x in labels):
            continue      # nothing to learn from

        out.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })

    if n_truncated:
        print(f"  dropped {n_truncated} examples longer than {max_len} tokens")
    return out

def collate(batch: list[dict], pad_token_id: int) -> dict:
    import torch

    width = max(len(b["input_ids"]) for b in batch)
    def pad(seq, value):
        return seq + [value] * (width - len(seq))

    return {
        "input_ids": torch.tensor([pad(b["input_ids"], pad_token_id) for b in batch]),
        "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
        "labels": torch.tensor([pad(b["labels"], IGNORE_INDEX) for b in batch]),
    }

def train(examples: list[SFTExample], cfg: TrainConfig):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        Trainer, TrainingArguments,
    )

    profile = detect_profile()
    if not profile.can_train_7b:
        raise SystemExit(
            f"{profile.name} has {profile.vram_gb:.0f} GB; QLoRA on a 7B needs "
            "~12 GB. Train on Kaggle."
        )

    dtype = torch.bfloat16 if supports_bf16(profile) else torch.float16
    print(f"profile {profile.name}, dtype {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("tokenizing...")
    data = build_tokenized(examples, tokenizer, cfg.max_seq_length)
    if not data:
        raise SystemExit("Nothing left after tokenization; check max_seq_length.")
    print(f"  {len(data)} examples, "
          f"median {sorted(len(d['input_ids']) for d in data)[len(data) // 2]} tokens")

    print(f"loading {cfg.base_model} in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",   # FlashAttention needs Ampere+; T4 is Turing
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=MODEL.gradient_checkpointing
    )
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(MODEL.lora_targets),
        bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    # warmup_ratio was removed in transformers 5; an int warmup_steps works everywhere.
    steps = cfg.epochs * max(1, len(data) // (cfg.batch_size * cfg.grad_accum))
    args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=math.ceil(0.03 * steps),
        logging_steps=5,
        save_strategy="epoch",
        bf16=supports_bf16(profile),
        fp16=not supports_bf16(profile),
        gradient_checkpointing=MODEL.gradient_checkpointing,
        optim="paged_adamw_8bit",     # keeps optimiser state off the 16 GB budget
        report_to=[],
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model, args=args, train_dataset=data,
        data_collator=lambda b: collate(b, tokenizer.pad_token_id),
    )
    trainer.train()

    adapter_dir = cfg.output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    (cfg.output_dir / "train_config.json").write_text(
        json.dumps({**cfg.__dict__, "output_dir": str(cfg.output_dir),
                    "n_examples": len(data)}, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nadapter saved to {adapter_dir}")
    print(f"use it with:  python generate.py --arms sft,rag_sft --adapter {adapter_dir}")
    return adapter_dir

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=None, help="path to train.jsonl")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--epochs", type=int, default=MODEL.num_epochs)
    ap.add_argument("--lr", type=float, default=MODEL.learning_rate)
    ap.add_argument("--max-seq-length", type=int, default=MODEL.max_seq_length)
    args = ap.parse_args()

    ensure_dirs()
    examples = load_sft(Path(args.data) if args.data else None)
    print(f"{len(examples)} training examples")

    cfg = TrainConfig(
        output_dir=Path(args.out) if args.out else (SFT_DIR / "run"),
        epochs=args.epochs,
        learning_rate=args.lr,
        max_seq_length=args.max_seq_length,
    )
    train(examples, cfg)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())