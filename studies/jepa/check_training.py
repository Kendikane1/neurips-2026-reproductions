"""Exercise one actual author optimizer step per arm on four matched CIFAR-10 images."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch

from score import REVISION


def run(source, data, arm):
    import numpy as np
    import torch
    import yaml
    sys.path.insert(0, str(source / "image"))
    from src import train

    if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Unexpected source revision")
    subprocess.run(["git", "-C", source, "diff", "--quiet", REVISION, "--", "image"], check=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    config = yaml.safe_load((source / "image/configs/cifar10_vits4_ep100.yaml").read_text())
    config["meta"].update(predictor_type=arm, pred_depth=4, use_bfloat16=False)
    config["mask"]["enc_mask_scale"] = [0.8, 0.9]
    config["data"].update(root_path=str(data), batch_size=4, num_workers=0, pin_mem=False)
    result = {"arm": arm, "scope": "one four-image CPU FP32 optimizer step", "revision": REVISION,
              "torch": torch.__version__, "seed": 0}
    original_model = train.init_model
    original_loader = train.make_cifar10
    state = {}

    def digest(tensor):
        return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()

    def model(**kwargs):
        encoder, predictor = original_model(**kwargs)
        state["weight"] = encoder.patch_embed.proj.weight
        result["initial_patch_embed_sha256"] = digest(state["weight"])
        return encoder, predictor

    def loader(**kwargs):
        ds, real, sampler = original_loader(**kwargs)
        result["train_images"] = len(ds)
        class FirstBatch:
            def __len__(self):
                # Use the full experiment's scheduler horizon.
                return len(ds) // 128

            def __iter__(self):
                # Force the same draws for both arms, independently of predictor construction.
                torch.manual_seed(0)
                np.random.seed(0)
                random.seed(0)
                batch, enc, pred = next(iter(real))
                result["batch_sha256"] = digest(batch[0])
                result["mask_sha256"] = [digest(m) for m in enc + pred]
                yield batch, enc, pred
        return ds, FirstBatch(), sampler

    class StepComplete(Exception):
        pass

    def measure(closure, **kwargs):
        loss, _, lr, wd, _ = closure()
        result.update(loss=loss, learning_rate=lr, weight_decay=wd,
                      updated_patch_embed_sha256=digest(state["weight"]))
        if not np.isfinite(loss) or result["updated_patch_embed_sha256"] == result["initial_patch_embed_sha256"]:
            raise RuntimeError("Training step did not produce a finite loss and a changed encoder")
        raise StepComplete

    def skip(*args, **kwargs):
        raise RuntimeError("Initialization diagnostic omitted in the one-step CPU check")

    with tempfile.TemporaryDirectory() as out:
        config["logging"]["folder"] = out
        with patch.multiple(train, init_model=model, make_cifar10=loader, gpu_timer=measure,
                            compute_mu_at_init=skip, compute_predictor_sensitivity=skip,
                            _compute_erank_from_loader=skip):
            try:
                train.main(config)
            except StepComplete:
                return result
    raise RuntimeError("No optimizer step observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=["standard", "residualpred"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    record = run(args.source.resolve(), args.data.resolve(), args.arm)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
