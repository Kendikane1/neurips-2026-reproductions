"""Check an author's layer-13 reference activation on a low-memory CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

from run_author import BASE_REPO, STUDY, check_data, read_jsonl


@torch.inference_mode()
def prefix_hidden(snapshot, ids, layer_id=13):
    """Unpadded single prompt, with the standard causal SDPA implementation."""
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    config._attn_implementation = "sdpa"
    if layer_id >= config.num_hidden_layers - 1:
        raise ValueError("This check targets an intermediate residual before the final RMSNorm")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    name = "model.embed_tokens.weight"
    with safe_open(snapshot / index[name], framework="pt", device="cpu") as f:
        embedding = f.get_slice(name)
        hidden = torch.stack([embedding[i:i + 1][0].float() for i in ids])[None, ...]
    positions = torch.arange(len(ids)).unsqueeze(0)
    rotary = LlamaRotaryEmbedding(config)(hidden, positions)
    for i in range(layer_id + 1):
        prefix = f"model.layers.{i}."
        with torch.device("meta"):
            layer = LlamaDecoderLayer(config, layer_idx=i)
        state = {}
        for key in layer.state_dict():
            name = prefix + key
            with safe_open(snapshot / index[name], framework="pt", device="cpu") as f:
                state[key] = f.get_tensor(name).float()
        layer.load_state_dict(state, assign=True, strict=True)
        hidden = layer.eval()(hidden, position_ids=positions, position_embeddings=rotary,
                              cache_position=positions[0], use_cache=False)[0]
        del state, layer
    return hidden[0, -1].contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "parquet", "texts", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    a = parser.parse_args()
    snapshot = a.snapshot.resolve(strict=True)
    pin = json.loads((STUDY / "model_revisions.json").read_text())["models"][BASE_REPO]
    if snapshot.name != pin["revision"] or hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest() != pin["config_sha256"]:
        raise ValueError("Unexpected model revision or configuration")
    folds = check_data(a.parquet, a.texts)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    outputs = []
    for fold, sign in ((0, "pos"), (1, "neg")):
        row = read_jsonl(a.texts / f"{sign}_{fold}.jsonl")[0]
        source_id, question = folds[fold][row["idx"]]
        ids = tokenizer(f"Q: {question}\nA: {row['answer']}")["input_ids"]
        hidden = prefix_hidden(snapshot, ids)
        if hidden.shape != (4096,) or not hidden.isfinite().all():
            raise ValueError("Invalid hidden state")
        outputs.append(dict(fold=fold, row_id=source_id, reference_class=sign,
                            reference_pair_index=0, tokens=len(ids), width=hidden.numel(),
                            l2_norm=hidden.norm().item(), mean=hidden.mean().item(),
                            first_eight=hidden[:8].tolist(),
                            fp32_sha256=hashlib.sha256(hidden.numpy().astype("<f4").tobytes()).hexdigest()))
    result = dict(scope="Two reference activations; no generation, fitted steering or judge score.",
                  model_revision=pin["revision"], device="cpu", dtype="float32",
                  decoder_layer_zero_based=13, torch_version=torch.__version__, records=outputs)
    with a.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
