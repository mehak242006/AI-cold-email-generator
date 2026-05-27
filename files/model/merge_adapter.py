import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from rich.console import Console

console = Console()

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "model/reachly-lora/final-adapter"
MERGED_OUTPUT = "model/reachly-merged"


def run():
    console.print("[bold blue]Merging LoRA adapter into base model[/bold blue]\n")

    if not Path(ADAPTER_PATH).exists():
        console.print(f"[red]Adapter not found at {ADAPTER_PATH}[/red]")
        console.print("Run model/train.py first.")
        return

    console.print("Loading base model (float16 for merge)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    console.print("Loading LoRA adapter...")
    peft_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    console.print("Merging weights... (this takes a few minutes)")
    merged_model = peft_model.merge_and_unload()

    console.print(f"Saving merged model to {MERGED_OUTPUT}...")
    Path(MERGED_OUTPUT).mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(MERGED_OUTPUT, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    tokenizer.save_pretrained(MERGED_OUTPUT)

    console.print(f"\n[green]Merged model saved to {MERGED_OUTPUT}[/green]")
    console.print("Update api/inference.py MODEL_PATH to point here.")


if __name__ == "__main__":
    run()
