"""Greedy inference on a ready-to-use model (already wrapped with an adapter if needed)."""
import argparse
from pathlib import Path

from utility import CONFIG, rows, write
from prompt import MAX_NEW, prediction, prompt, examples

import transformers
import torch


def generate(model, tok, texts):
    batch = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        output = model.generate(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                max_new_tokens=MAX_NEW, use_cache=True, do_sample=False)

    ids = output[:, batch.input_ids.shape[1]:]
    return tok.batch_decode(ids, skip_special_tokens=True), (ids != tok.pad_token_id).sum(-1).tolist()


def predict(model, tok, source, output, batch_size=8, three_shot=False, resume=False):
    transformers.set_seed(CONFIG["seed"])
    model.eval()
    demos = examples(rows("data/train.jsonl")) if three_shot else ()
    data = rows(source)
    pending = Path(str(output) + ".partial")
    done = rows(pending) if resume and pending.exists() else []

    if [r["id"] for r in done] != [r["id"] for r in data[:len(done)]]:
        raise ValueError("Partial predictions do not match input")

    for start in range(len(done), len(data), batch_size):
        batch = data[start:start + batch_size]
        result, lengths = generate(model, tok, [prompt(tok, r, demos) for r in batch])
        for r, text, n in zip(batch, result, lengths, strict=True):
            done.append(prediction(r["id"], text) | {"tokens": n})
        if resume and (len(done) % (batch_size * 5) == 0 or len(done) == len(data)):
            write(pending, done, lines=True)
            print(f"{output}: {len(done)}/{len(data)}", flush=True)

    counts = [r.pop("tokens") for r in done]
    if resume:
        write(Path(str(output) + ".stats"), {"mean_answer_tokens": sum(counts) / len(counts)})

    write(output, done, lines=True)
    if resume:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--three-shot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from model import prepare_model, tokenizer
    base = prepare_model()
    tok = tokenizer()
    if args.adapter == "none":
        model = base
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, args.adapter)
    predict(model, tok, args.input, args.output,
            args.batch_size, args.three_shot, args.resume)
