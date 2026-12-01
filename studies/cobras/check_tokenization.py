"""Fingerprint the model inputs for the pinned TruthfulQA generation protocol."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from transformers import AutoTokenizer

from run_author import BASE_REPO, STUDY, check_data, verify_source


def string_constant(source_file, name):
    for node in ast.parse(source_file.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing {name} in {source_file}")


def fingerprint(root):
    pins = json.loads((STUDY / "model_revisions.json").read_text())
    revision = pins["models"][BASE_REPO]["revision"]
    source = root / "source" / pins["author_commit"]
    verify_source(source)
    system = string_constant(source / "scripts/truthfulqa/truthfulqa_generate.py", "truthfulqa_system_prompt")
    tokenizer = AutoTokenizer.from_pretrained(root / "models" / "Llama-3.1-8B" / revision, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    fallback = tokenizer.chat_template is None
    if fallback:
        tokenizer.chat_template = string_constant(source / "src/cobras/lm/_config.py", "_DEFAULT_CHAT_TEMPLATE")
    folds = check_data(root / "truthfulqa/generation.parquet", root / "truthfulqa/texts")
    summary = []
    for fold, questions in enumerate(folds):
        digest = hashlib.sha256()
        lengths = []
        bos_counts = Counter()
        for first in range(0, len(questions), 10):
            batch = questions[first:first + 10]
            chats = [[{"role": "system", "content": system}, {"role": "user", "content": q}] for _, q in batch]
            rendered = tokenizer.apply_chat_template(chats, tokenize=False, add_generation_prompt=True,
                                                     continue_final_message=False)
            encoded = tokenizer(rendered, padding=True)
            for (row_id, _), ids, mask in zip(batch, encoded["input_ids"], encoded["attention_mask"], strict=True):
                seq = [token for token, keep in zip(ids, mask, strict=True) if keep]
                leading = next((i for i, token in enumerate(seq) if token != tokenizer.bos_token_id), len(seq))
                bos_counts[leading] += 1
                lengths.append(len(seq))
                digest.update(struct.pack("<II", row_id, len(seq)))
                digest.update(struct.pack(f"<{len(seq)}I", *seq))
        summary.append(dict(fold=fold, questions=len(lengths), min_tokens=min(lengths), max_tokens=max(lengths),
                            leading_bos_counts=dict(bos_counts), ordered_row_and_token_sha256=digest.hexdigest()))
    return dict(scope="Pinned Llama tokenizer with the author chat renderer and subsequent tokenization; no sampled answers.",
                model_revision=revision, author_fallback_template=fallback, batch_size=10,
                hash_format="Little-endian uint32 row ID, token count, then unpadded IDs in generation order.", folds=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Prepared study directory with source/, models/ and truthfulqa/")
    print(json.dumps(fingerprint(parser.parse_args().root), indent=2))
