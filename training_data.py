"""Training data preparation: shuffling, negative examples, tokenization."""
import random

from prompt import compact, negative, prompt


def training_rows(train, seed, size=None, augment=True):
    rng = random.Random(seed)
    rows = rng.sample(train, len(train))
    total = size if size is not None else len(train) * 5 // 4
    if not augment:
        return rows[:size]
    count = total // 5
    positive = rows[:total - count]
    eligible = [n for row in positive if (n := negative(row)) is not None]
    result = positive + rng.sample(eligible, count)
    rng.shuffle(result)
    return result


def encode(tok, row):
    prefix = tok.encode(prompt(tok, row), add_special_tokens=False)
    target = tok.encode(compact(row["answers"]), add_special_tokens=False) + [tok.eos_token_id]
    return {"input_ids": prefix + target,
            "attention_mask": [1] * (len(prefix) + len(target)),
            "labels": [-100] * len(prefix) + target}
