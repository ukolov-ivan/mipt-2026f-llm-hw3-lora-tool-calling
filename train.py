"""One controlled pilot or the full SFT run chosen on dev."""
import argparse
import math
import shutil
import time
from pathlib import Path

import datasets
import peft
import transformers
import torch

from utility import CONFIG, RUNS_DIR, read, rows, write
from model import tokenizer, prepare_model
from training_data import encode, training_rows

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv",
             "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]


class CompletionTrainer(transformers.Trainer):
    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        labels = inputs["labels"]
        keep = int((labels != -100).sum(1).max()) + 1
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            logits_to_keep=keep, labels=labels[:, -keep:].contiguous(),
            num_items_in_batch=num_items_in_batch, use_cache=False)
        return (outputs.loss, outputs) if return_outputs else outputs.loss


def lora_config(spec):
    return peft.LoraConfig(
        task_type="CAUSAL_LM", r=spec["rank"],
        lora_alpha=spec["alpha"],
        lora_dropout=0.0, target_modules=ATTENTION
        if spec["target"] == "attention" else "all-linear", bias="none"
    )


def train_options(out, config, seed):
    return {
        "output_dir": str(out / "checkpoints"),
        "report_to": "none",
        "per_device_train_batch_size": config["batch"],
        "gradient_accumulation_steps": config["accumulation"],
        "learning_rate": config["learning_rate"],
        "num_train_epochs": config.get("epochs", 1),
        "warmup_steps": 0.05,
        "lr_scheduler_type": "cosine",
        "weight_decay": config.get("weight_decay", 0.01),
        "seed": seed,
        "data_seed": seed,
        "logging_steps": 1,
        "save_steps": 25,
        "save_total_limit": 2,
        "fp16": True,
        "bf16": False,
        "activation_checkpointing": False,
        "optim": "adamw_torch",
        "dataloader_num_workers": 0
    }


def fit(trainer, out, **info):
    from importlib.metadata import version

    checkpoints = out / "checkpoints"
    candidates = [
        p for p in checkpoints.glob("checkpoint-*")
        if (p / "timing.json").exists()]
    last = max(candidates, key=lambda p: int(p.name.split("-")[-1]), default=None)
    previous = read(
        last / "timing.json") if last else {"seconds": 0, "peak_memory_gb": 0}
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()

    def timing():
        return dict(
            seconds=previous["seconds"] + time.monotonic() - start,
            peak_memory_gb=max(
                previous["peak_memory_gb"],
                torch.cuda.max_memory_allocated() / 2 ** 30))

    class Progress(transformers.TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            write(checkpoints / f"checkpoint-{state.global_step} "/"timing.json", timing())

    adapter = out / "adapter"
    saved = transformers.TrainerState.load_from_json(
        str(last / "trainer_state.json")) if last else None

    if saved and saved.global_step == saved.max_steps and saved.global_step > 0:
        adapter.mkdir(exist_ok=True)
        for name in (
                "adapter_config.json", "adapter_model.safetensors", "README.md"):
            if (last / name).exists():
                shutil.copyfile(last / name, adapter / name)
        state, stats = saved, previous
    else:
        trainer.add_callback(Progress())
        trainer.train(resume_from_checkpoint=str(last) if last else None)
        torch.cuda.synchronize()
        state, stats = trainer.state, timing()
        trainer.model.save_pretrained(adapter, safe_serialization=True)

    def strict_history(history):
        """Preserve AMP overflows as explicit strings in the diagnostic log only."""
        return [{key: str(value) if isinstance(value, float) and not math.isfinite(value) else value
             for key, value in record.items()} for record in history]

    write(out / "history.json", strict_history(state.log_history))

    info["nonfinite_grad_steps"] = [
        r["step"] for r in state.log_history
        if not math.isfinite(float(r.get("grad_norm", 0)))]
    info.update(
        trainable_params=sum(
            p.numel() for p in trainer.model.parameters() if p.requires_grad),
        train_minutes=stats["seconds"] / 60,
        peak_memory_gb=stats["peak_memory_gb"],
        steps=state.global_step, gpu=torch.cuda.get_device_name(),
        versions={p: version(p)
                  for p
                  in ("torch", "transformers", "trl", "peft", "accelerate")})
    return info


def train(name, seed=None, output=None, tok=None):
    """Train a pilot or final adapter. Loads its own base (LoRA injection is
    destructive + nf4 needs a quantized base), but accepts a shared tokenizer."""
    out = Path(output) if output else RUNS_DIR / name
    if (out / "train.json").exists():
        return

    seed = seed if seed is not None else CONFIG["seed"]
    transformers.set_seed(seed)

    variant = read(
        RUNS_DIR / "selection.json")["name"] if name == "final" else name
    spec = CONFIG["variants"]["linear16" if name == "plain" else variant]
    data = training_rows(
        rows("data/train.jsonl"),
        seed, None if name == "final" else CONFIG["pilot_size"], name != "plain")

    tok = tok or tokenizer()
    ds = datasets.Dataset.from_list([encode(tok, r) for r in data])
    model = peft.get_peft_model(
        prepare_model(
            spec.get("quantized", False),
            training=True),
        lora_config(spec))
    model.print_trainable_parameters()

    options = train_options(out, CONFIG, seed)
    options.update(train_sampling_strategy="group_by_length")
    trainer = CompletionTrainer(
        model=model, args=transformers.TrainingArguments(**options),
        train_dataset=ds, processing_class=tok,
        data_collator=transformers.DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8)
    )

    stats = fit(trainer, out, name=name, variant=variant, spec=spec,
                examples=len(ds), negatives=sum(not r["answers"] for r in data))
    write(out / "train.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--name", choices=[*CONFIG["variants"], "plain", "final"],
        default="final")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    train(args.name, args.seed, args.output)
