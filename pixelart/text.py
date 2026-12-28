"""Frozen token features for short inventory prompts."""
from pathlib import Path

import torch

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIRECTORY = Path("data/minilm")


def load_encoder():
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DIRECTORY, local_files_only=True)
    model = AutoModel.from_pretrained(DIRECTORY, local_files_only=True,
                                     use_safetensors=True).eval().requires_grad_(False)
    return tokenizer, model


@torch.no_grad()
def encode(prompts, encoder=None):
    tokenizer, model = encoder or load_encoder()
    inputs = tokenizer(prompts, return_tensors="pt", padding="max_length",
                       max_length=32, truncation=True)
    chunks = [model(**{key: a[i:i+64] for key, a in inputs.items()}).last_hidden_state
              for i in range(0, len(prompts), 64)]
    return torch.cat(chunks), inputs.attention_mask.bool()


def captions(rows):
    # The pilot captions include a shared style suffix. Also train on short prompts.
    full = [r["caption"] for r in rows]
    short = [f"a {r['color']} {r['family']}" if r.get("color") else r["caption"] for r in rows]
    return short + full + [""]


def guided(model, context, scale):
    """Context has one row per prompt followed by one empty prompt."""
    if scale == 1:
        return lambda x, t: model(x, t, tuple(a[:-1] for a in context))
    paired = tuple(torch.cat((a[:-1], a[-1:].expand_as(a[:-1]))) for a in context)

    def predict(x, t):
        prediction = model(torch.cat((x, x)), torch.cat((t, t)), paired)
        conditional, empty = prediction.chunk(2)
        return empty + scale * (conditional - empty)

    return predict


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(ENCODER, revision=REVISION, local_dir=DIRECTORY,
                      allow_patterns=["model.safetensors", "config.json", "tokenizer.json",
                                      "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"])
