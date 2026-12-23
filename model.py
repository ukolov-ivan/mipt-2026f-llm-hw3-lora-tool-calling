import json
from pathlib import Path

import transformers
import torch
import peft

_RUNTIME = json.loads(Path("runtime.json").read_text())
BASE = _RUNTIME["model"]
REVISION = _RUNTIME["revision"]

def tokenizer():
    tok = transformers.AutoTokenizer.from_pretrained(BASE, revision=REVISION, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def prepare_model(quantized=False, training=False):
    kwargs = dict(revision=REVISION, dtype=torch.float32 if training else torch.float16,
                  device_map={"": 0}, attn_implementation="sdpa")
    if quantized:
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
    model = transformers.AutoModelForCausalLM.from_pretrained(BASE, **kwargs)
    if training and quantized:
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    return model
