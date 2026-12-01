"""Fingerprint Table 2's calibration pools using the pinned author loader."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from pilot import MODEL, MODEL_SHA, SOURCE


def check(source):
    import subprocess
    import torch
    from huggingface_hub import snapshot_download

    assert subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() == SOURCE
    assert Path(snapshot_download(MODEL, local_files_only=True)).name == MODEL_SHA
    sys.path.insert(0, str(source / "fake_quant"))
    from data_utils import expand_dataset, get_wikitext2

    def update(digest, tensor):
        digest.update(tensor.numpy().astype("<i8", copy=False).tobytes())

    seeds = {}
    for seed in (0, 1, 2):
        rows = get_wikitext2(256, seed, 4096, MODEL, None)
        assert len(rows) == 256
        base, expanded = hashlib.sha256(), hashlib.sha256()
        for row in rows:
            x, _ = row
            assert tuple(x.shape) == (1, 4096)
            update(base, x)
            shifts = expand_dataset([row], 8)
            assert len(shifts) == 8
            for i, (shifted, _) in enumerate(shifts):
                assert torch.equal(shifted, torch.roll(x, i * 512, -1))
                update(expanded, shifted)
        seeds[seed] = {"base_sha256": base.hexdigest(), "expanded_sha256": expanded.hexdigest()}
    test = get_wikitext2(256, 0, 4096, MODEL, None, eval_mode=True).input_ids
    digest = hashlib.sha256()
    update(digest, test)
    return dict(source=SOURCE, model=MODEL_SHA, calibration=[256, 4096], expansion=8,
                encoding="contiguous little-endian int64 token IDs", seeds=seeds,
                test_sha256=digest.hexdigest(), test_tokens=test.numel(), evaluation_context=2048,
                evaluation_windows=test.numel() // 2048, tail_tokens=test.numel() % 2048)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(check(parser.parse_args().source.resolve()), indent=2))
