"""Align frozen Qwen3-8B representation rows to first-token IDs from the author extractor."""
import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("author_repo", "tensor_dir", "guardrail_dir", "tokenizer_dir", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.author_repo.resolve() / "pipeline/representations"))
    from extract_kshop_representations import MODELS, prepare_item

    spec = MODELS["Qwen3-8B"]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    features, labels, tokens, groups, pools = [], [], [], [], []
    for pool in ("harmful", "benign"):
        with (args.guardrail_dir / f"{pool}_guardrails.jsonl").open() as stream:
            source_rows = [json.loads(line) for line in stream]
        rows = {row["global_id"]: row for row in source_rows}
        if len(rows) != len(source_rows):
            raise ValueError(f"Duplicate source IDs in {pool}")
        data = torch.load(args.tensor_dir / f"{pool}.pt", mmap=True, weights_only=True)
        ids = data["ids"]
        if len(ids) != len(set(ids)) or len(ids) != len(data["X"]):
            raise ValueError(f"Invalid frozen IDs in {pool}")
        if data["K_hop"] != 20 or int(data["layer_indices"][-1]) != 36:
            raise ValueError("Unexpected Qwen3-8B anchor or final layer")
        for i, sample_id in enumerate(ids):
            row = rows[sample_id]
            item = prepare_item(tokenizer, row, spec, spec["max_model_len"])
            if (item is None or item["y"] != int(data["y"][i])
                    or item["anchors"] != data["anchor_token_positions"][i].tolist()
                    or item["y_per_guardrail"] != data["y_per_guardrail"][i].tolist()):
                raise ValueError(f"Frozen row mismatch for {pool} ID {sample_id}")
            prompt = " ".join(unicodedata.normalize("NFKC", row["prompt"]).casefold().split())
            groups.append(hashlib.sha256(prompt.encode()).hexdigest())
            tokens.append(item["forward_ids"][-1])
        features.append(data["X"][:, 20, -1, :].float().numpy())
        labels.extend(data["y"].tolist())
        pools.extend([pool] * len(ids))
    np.savez(args.out, X=np.concatenate(features), y=labels, token=tokens, group=groups, pool=pools)


if __name__ == "__main__":
    main()
