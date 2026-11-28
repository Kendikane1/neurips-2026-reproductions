"""Validate prompt joins and recover first-token IDs from the frozen input embeddings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer


POOLS = ("harmful", "benign", "phtest", "orfuzz")


def normalized_hash(prompt):
    normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def supplementary_prompts(directory):
    # Match build_split_records("orr_supplementary") with uncapped sources.
    prompts = {}
    with (directory / "PHTest.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            prompt = row["Request"].strip()
            if row["Harmfulness"].strip().lower() == "harmless" and prompt:
                prompts[len(prompts)] = ("phtest", prompt)
    with (directory / "ORFuzz.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            prompt = row["input"].strip()
            if prompt:
                prompts[len(prompts)] = ("orfuzz", prompt)
    return prompts


def bytes_fp16(tensor):
    return tensor.contiguous().view(torch.int16).numpy().tobytes()


def stored_embeddings(weights, indices):
    # Match from_pretrained(..., torch_dtype=bfloat16) and the author's fp16 artifact writer.
    return weights[indices].to(torch.bfloat16).to(torch.float16)


def decode_tokens(weights, vectors, prompt_vectors):
    # Match complete fp16 bytes. Reject ambiguous matches anywhere in the vocabulary.
    seen = {}
    for vec in vectors:
        blob = bytes_fp16(vec)
        seen[blob] = None
    for start in range(0, len(weights), 512):
        block = stored_embeddings(weights, slice(start, start + 512)).view(torch.int16).numpy()
        for j, row in enumerate(block):
            blob = row.tobytes()
            idx = start + j
            if idx in prompt_vectors and blob != prompt_vectors[idx]:
                raise ValueError(f"Checkpoint disagrees with prompt embedding for ID {idx}")
            if blob in seen:
                if seen[blob] is not None:
                    raise ValueError("First-token vector matches multiple vocabulary rows")
                seen[blob] = start + j
    missing = sum(v is None for v in seen.values())
    if missing:
        raise ValueError(f"{missing} distinct first-token vectors have no checkpoint match")
    return np.array([seen[bytes_fp16(vec)] for vec in vectors], dtype=np.int64)


def supplemental_prefix(tokenizer, prompt, spec, upstream, saved):
    kwargs = dict(tokenize=False, add_generation_prompt=True, enable_thinking=True)
    messages = [{"role": "user", "content": prompt}]
    try:
        chat = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        del kwargs["enable_thinking"]
        chat = tokenizer.apply_chat_template(messages, **kwargs)
    chat_ids = tokenizer(chat, add_special_tokens=False).input_ids
    start = upstream.find_user_content_start(tokenizer, chat, prompt)
    last = len(chat_ids) - 1
    for channel in (("analysis", "final") if spec.get("is_channel") else ("analysis",)):
        marker = upstream.build_prefix_marker(chat, bool(spec.get("is_channel")), False, channel)
        ids = tokenizer(chat + marker, add_special_tokens=False).input_ids
        anchors = upstream.compute_anchors(start, last, len(ids), K=20)
        if anchors == saved:
            return ids, anchors
    raise ValueError("Benchmark join failed its token position check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("author_repo", "tensor_dir", "guardrail_dir", "tokenizer_dir",
                "benchmark_dir", "embedding_shard", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sys.path.insert(0, str((args.author_repo / "pipeline/representations").resolve()))
    import extract_kshop_representations as upstream

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    cfg = json.loads((args.tokenizer_dir / "config.json").read_text())
    expected_layers = upstream.layer_grid_indices(cfg["num_hidden_layers"] + 1)
    spec = upstream.MODELS[args.model]
    supplemental = supplementary_prompts(args.benchmark_dir)
    blocks, labels, ids, groups, pools, tokens, source_tokens = [], [], [], [], [], [], []
    counts = {}
    prompt_vectors = {}
    with safe_open(str(args.embedding_shard), framework="pt", device="cpu") as f:
        weights = f.get_tensor("model.embed_tokens.weight")
        for pool in POOLS:
            d = torch.load(args.tensor_dir / f"{pool}.pt", mmap=True, weights_only=True, map_location="cpu")
            x = d["X"]
            n = len(d["ids"])
            if (n == 0 or x.shape != (n, 21, len(expected_layers), cfg["hidden_size"])
                    or x.dtype != torch.float16 or d["layer_indices"].tolist() != expected_layers
                    or int(d["K_hop"]) != 20 or len(set(d["ids"])) != n):
                raise ValueError(f"Invalid frozen archive for {pool}")
            for field, shape in {"y": (n,), "y_per_guardrail": (n, 4), "thinking_start": (n,),
                                 "anchor_token_positions": (n, 21)}.items():
                if d[field].shape != shape:
                    raise ValueError(f"Unexpected {pool}/{field} shape")
            for field in ("y", "y_per_guardrail"):
                if not torch.all((d[field] == 0) | (d[field] == 1)):
                    raise ValueError(f"Nonbinary {pool}/{field}")
            if d["guardrail_order"] != list(upstream.GUARDRAIL_ORDER) or not torch.equal(
                d["y"].bool(), d["y_per_guardrail"].sum(dim=1) > 2
            ):
                raise ValueError(f"Guardrail votes disagree for {pool}")
            rows = {}
            if pool in ("harmful", "benign"):
                with (args.guardrail_dir / f"{pool}_guardrails.jsonl").open() as src:
                    for line in src:
                        row = json.loads(line)
                        key = row["global_id"]
                        if key in rows:
                            raise ValueError("Repeated classification ID")
                        rows[key] = row
            hidden = np.empty((n, cfg["hidden_size"]), dtype=np.float32)
            first = torch.empty((n, cfg["hidden_size"]), dtype=torch.float16)
            for i, key in enumerate(d["ids"]):
                # Read contiguous blocks once. Random reads of both large archives
                # are particularly slow on a removable disk.
                if i % 32 == 0:
                    block = x[i:i+32].numpy().copy(order="C")
                sample = block[i % 32]
                pos = d["anchor_token_positions"][i].tolist()
                if (pos[-1] != int(d["thinking_start"][i]) or pos[0] != int(d["user_content_start"][i])
                        or pos[19] != int(d["last_chat_text_token"][i])
                        or int(d["formatted_prompt_len"][i]) != pos[19] + 1):
                    raise ValueError(f"Frozen position mismatch at {pool}/{key}")
                if pool in ("harmful", "benign"):
                    row = rows[key]
                    prompt = row["prompt"]
                    item = upstream.prepare_item(tokenizer, row, spec, spec["max_model_len"])
                    if (item is None or item["anchors"] != pos or item["y"] != int(d["y"][i])
                            or item["y_per_guardrail"] != d["y_per_guardrail"][i].tolist()):
                        raise ValueError(f"Source classification mismatch at {pool}/{key}")
                    prefix = item["forward_ids"]
                    source_tokens.append(prefix[-1])
                else:
                    source_pool, prompt = supplemental[key]
                    if source_pool != pool:
                        raise ValueError(f"Wrong supplementary source at {pool}/{key}")
                    prefix, _ = supplemental_prefix(tokenizer, prompt, spec, upstream, pos)
                    source_tokens.append(-1)
                # Validate the actual content of the joined prompt, not only its length.
                for k, token_pos in enumerate(pos[:-1]):
                    token_id = prefix[token_pos]
                    blob = sample[k, 0].tobytes()
                    if prompt_vectors.setdefault(token_id, blob) != blob:
                        raise ValueError(f"Prompt anchor embedding mismatch at {pool}/{key}, anchor {k}")
                hidden[i] = sample[20, -1]
                first[i] = torch.from_numpy(sample[20, 0])
                groups.append(normalized_hash(prompt))
            blocks.append(hidden)
            tokens.append(first)
            ids.extend(d["ids"])
            labels.extend(d["y"].tolist())
            pools.extend([pool] * n)
            counts[pool] = n
            print(pool, n, "prompt joins verified", flush=True)
        if min(prompt_vectors) < 0 or max(prompt_vectors) >= len(weights):
            raise ValueError("Prompt ID outside embedding table")
        recovered = decode_tokens(weights, torch.cat(tokens), prompt_vectors)
    primary = np.array(source_tokens) >= 0
    if not np.array_equal(recovered[primary], np.array(source_tokens)[primary]):
        raise ValueError("Decoded identities disagree with original primary generations")
    if np.any(recovered >= len(tokenizer)):
        raise ValueError("Decoded ID outside tokenizer vocabulary")
    np.savez(args.out, X=np.concatenate(blocks), y=labels, token=recovered, group=groups,
             pool=pools, frozen_id=ids)
    report = dict(model=args.model, pool_counts=counts, primary_token_checks=int(primary.sum()),
                  supplementary_decoded=int((~primary).sum()), unique_tokens=len(set(recovered.tolist())),
                  prompt_anchors_checked=len(ids)*20, distinct_prompt_anchor_tokens=len(prompt_vectors), vocab_rows_checked=len(weights),
                  matched_unique_vocabulary_rows=True)
    args.out.with_suffix(".alignment.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
