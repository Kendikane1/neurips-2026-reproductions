"""Check the old and new seed-0 GPT-2 IOI generators before joining graph IDs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer


def load_dataset(path, tokenizer):
    spec = importlib.util.spec_from_file_location("ioi_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IOIDataset(model_family="gpt2", prompt_type="mixed", N=256, tokenizer=tokenizer,
                             prepend_bos=False, seed=0, device="cpu")


def check(acc, accpp, snapshot, library=None):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    old = load_dataset(acc / "ioi_dataset.py", tokenizer)
    new = load_dataset(accpp / "lib/accpp_tracer/src/accpp_tracer/datasets/ioi.py", tokenizer)
    candidates = [new]
    if library is not None:
        candidates.append(load_dataset(library / "src/accpp_tracer/datasets/ioi.py", tokenizer))
    positions = sorted(old.word_idx)
    for candidate in candidates:
        if old.sentences != candidate.sentences or not torch.equal(old.toks, candidate.toks):
            raise ValueError("Prompt text or token IDs differ between the pinned generators")
        if set(positions) != set(candidate.word_idx):
            raise ValueError("The generators expose different role positions")
        for name in positions:
            if not torch.equal(old.word_idx[name], candidate.word_idx[name]):
                raise ValueError(f"Role positions disagree for {name}")
    rows = []
    for i, sentence in enumerate(old.sentences):
        record = [i, sentence, old.toks[i].tolist(), *[int(old.word_idx[k][i]) for k in positions]]
        rows.append(hashlib.sha256(json.dumps(record, ensure_ascii=False).encode()).hexdigest())
    return {"generated_prompts": len(rows), "roles_compared": positions,
            "prompt_token_role_sha256_by_id": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("acc", "accpp", "snapshot"):
        p.add_argument(name, type=Path)
    p.add_argument("--library", type=Path, help="Also compare the standalone tracer dataset generator.")
    args = p.parse_args()
    print(json.dumps(check(args.acc, args.accpp, args.snapshot, args.library), indent=2))
