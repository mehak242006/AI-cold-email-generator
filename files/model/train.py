import os
import json
import torch
from pathlib import Path
from dataclasses import dataclass, field

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)
from trl import SFTTrainer
from rich.console import Console

console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class ReachlyTrainConfig:
    # Model — change to "mistralai/Mistral-7B-v0.1" for the real model
    # For quick CPU testing use "microsoft/phi-2" (2.7B, runs without GPU)
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    dataset_path: str = "data/training_pairs.jsonl"
    output_dir: str = "model/reachly-lora"

    # LoRA hyperparameters
    lora_r: int = 16           # Rank — higher = more capacity, more VRAM
    lora_alpha: int = 32       # LoRA scaling factor (usually 2x rank)
    lora_dropout: float = 0.05
    # Which weight matrices to adapt. q/v is standard; add k, o for richer adaptation
    lora_target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])

    # Training
    num_epochs: int = 3
    batch_size: int = 2         # Reduce to 1 if OOM
    grad_accumulation: int = 8  # Effective batch = batch_size * grad_accumulation = 16
    learning_rate: float = 2e-4
    max_seq_length: int = 1024
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    weight_decay: float = 0.01

    # 4-bit quantisation — reduces VRAM by ~75% with minimal quality loss
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = True

    # Misc
    seed: int = 42
    save_steps: int = 100
    logging_steps: int = 10
    eval_split: float = 0.05   # 5% held out for validation


cfg = ReachlyTrainConfig()

# ── Load dataset ──────────────────────────────────────────────────────────────

def load_dataset_from_jsonl(path: str) -> Dataset:
    console.print(f"Loading dataset from {path}...")
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise ValueError(f"No records found in {path}. Run build_dataset.py first.")

    console.print(f"Loaded {len(records)} training pairs")
    return Dataset.from_list(records)


def format_prompt(example: dict) -> str:
    """
    Format each training example into the chat template Mistral expects.
    The model learns to map the [INST] input to the ideal email output.
    """
    return f"<s>[INST] {example['input']} [/INST] {example['output']}</s>"


# ── Load model + tokenizer ────────────────────────────────────────────────────

def load_model_and_tokenizer():
    console.print(f"Loading base model: {cfg.base_model}")
    console.print("(First run downloads ~14GB — subsequent runs use cache)\n")

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = None
    if cfg.use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=cfg.use_nested_quant,
        )
        console.print("4-bit quantisation enabled (saves ~75% VRAM)")
    else:
        console.print("[yellow]No GPU detected — running on CPU. Will be slow.[/yellow]")
        console.print("Consider using Google Colab with a T4 GPU for real training.")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    if cfg.use_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    return model, tokenizer


# ── Apply LoRA ─────────────────────────────────────────────────────────────────

def apply_lora(model) -> object:
    console.print(f"\nApplying LoRA (r={cfg.lora_r}, alpha={cfg.lora_alpha})...")
    console.print(f"Target modules: {cfg.lora_target_modules}")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    console.print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    console.print("(This is what makes LoRA feasible on consumer hardware)\n")

    return model


# ── Training arguments ─────────────────────────────────────────────────────────

def get_training_args() -> TrainingArguments:
    return TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accumulation,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        fp16=torch.cuda.is_available(),
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        evaluation_strategy="steps",
        eval_steps=cfg.save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",       # Set to "wandb" if you want experiment tracking
        seed=cfg.seed,
        dataloader_num_workers=0,
        optim="paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    console.print("[bold blue]Reachly LoRA Fine-Tuning[/bold blue]")
    console.print(f"Base model: {cfg.base_model}")
    console.print(f"Dataset: {cfg.dataset_path}\n")

    # Load data
    dataset = load_dataset_from_jsonl(cfg.dataset_path)

    # Train/eval split
    split = dataset.train_test_split(test_size=cfg.eval_split, seed=cfg.seed)
    train_ds = split["train"]
    eval_ds = split["test"]
    console.print(f"Train: {len(train_ds)} | Eval: {len(eval_ds)}\n")

    # Load model
    model, tokenizer = load_model_and_tokenizer()
    model = apply_lora(model)

    # Trainer
    training_args = get_training_args()
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        args=training_args,
        formatting_func=format_prompt,
        max_seq_length=cfg.max_seq_length,
        packing=False,
    )

    console.print("[bold green]Starting training...[/bold green]")
    console.print(f"Epochs: {cfg.num_epochs} | Effective batch: {cfg.batch_size * cfg.grad_accumulation}\n")

    trainer.train()

    # Save LoRA adapter
    adapter_path = os.path.join(cfg.output_dir, "final-adapter")
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    console.print(f"\n[bold green]Training complete![/bold green]")
    console.print(f"LoRA adapter saved to: {adapter_path}")
    console.print("\nNext steps:")
    console.print("  1. Merge weights: python model/merge_adapter.py")
    console.print("  2. Run inference: uvicorn api.inference:app --reload")


if __name__ == "__main__":
    run()
