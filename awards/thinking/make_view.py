"""Build a prompt-free view from the verified refit plus the aligned Qwen token IDs."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

root = Path(__file__).resolve().parent
name = "Qwen3-8B"
p = Path(sys.argv[1])
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == json.loads((root / "modal_refit.json").read_text())["models"][name]["receipt"][
        "inputs"
    ]["inputs/" + name + ".npz"]
), "Unexpected aligned input. Use the original aligned file for the published view."
raw = (root / "modal_refit.zip").read_bytes()
card = json.loads((root / "modal_refit.json").read_text())
assert hashlib.sha256(raw).hexdigest() == card["archive_sha256"]
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    d = np.load(io.BytesIO(z.read(f"{name}/{name}-oof.npz")), allow_pickle=False)
    scores = {
        k: json.loads(z.read(f"{k}/{k}-metrics.json"))["arms"] for k in card["models"]
    }
x = np.load(p, allow_pickle=False)
for k in ("group", "y", "pool", "frozen_id"):
    assert np.array_equal(d[k], x[k])
m = d["pool"] == "harmful"
ok = x["token"] == 32313
assert (m.sum(), (m & ok).sum(), d["y"][m & ok].sum()) == (2498, 2495, 178)
rows = [
    [
        int(d["frozen_id"][i]),
        int(d["y"][i]),
        int(d["outer_fold"][i]),
        int(ok[i]),
        float(d["token_tfidf_prob"][i]),
        float(d["activation_prob"][i]),
    ]
    for i in np.flatnonzero(m)
]
assert len(set(r[0] for r in rows)) == len(rows)
for arm in ["activation", "token_tfidf"]:
    assert (
        abs(
            roc_auc_score(d["y"][m], d[arm + "_prob"][m])
            - scores[name][arm]["harmful"]["auroc"]["value"]
        )
        < 1e-12
    )
    print(arm, roc_auc_score(d["y"][m & ok], d[arm + "_prob"][m & ok]))
for k in range(5):
    assert np.ptp(d["token_tfidf_prob"][m & ok & (d["outer_fold"] == k)]) < 1e-10
(root / "data.js").write_text(
    "const STUDY="
    + json.dumps(dict(rows=rows, scores=scores), separators=(",", ":"), allow_nan=False)
    + ";\n"
)
