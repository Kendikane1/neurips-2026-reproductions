"""Verify the packaged graph counts, pooled reference scores and execution-log hashes."""
import ast
import gzip
import hashlib
import json
import math
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree


STUDY = Path(__file__).resolve().parent
GRAPHML = "{http://graphml.graphdrawing.org/xmlns}"
REFERENCES = {
    "gpt2-small/ioi": "gpt2_ioi",
    "gpt2-small/gp": "gpt2_gp",
    "gpt2-small/gt": "gpt2_gt",
    "pythia-160m/ioi": "pythia_ioi",
}


def load(name):
    return json.loads((STUDY / name).read_bytes())


def verify_sizes():
    table = load("table1_progress.json")
    assert len(table) == 8
    expected_files = set()
    with tarfile.open(STUDY / "accpp_prompt_graphs.tar.gz") as archive:
        for setting, row in table.items():
            model, task = setting.split("/")
            raw = (STUDY / row["evidence"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row["evidence_sha256"]
            prompts = json.loads(raw)["prompt_records"]
            assert [p["id"] for p in prompts] == list(range(row["candidates"]))
            paired = [p for p in prompts if p["accpp"]]
            assert [p["id"] for p in paired] == [p["id"] for p in prompts if p["acc"]]
            assert len(paired) == row["paired"] == row["archived"] == row["retraced"]
            for p in paired:
                name = f"{setting}/{model}_{task}_n{len(prompts)}_{p['id']}_0_dynamic_ig.graphml"
                expected_files.add(name)
                data = archive.extractfile(name).read()
                assert hashlib.sha256(data).hexdigest() == p["accpp"]["sha256"], name
                graph = ElementTree.fromstring(data).find(GRAPHML + "graph")
                for metric, tag in (("nodes", "node"), ("edges", "edge")):
                    assert len(graph.findall(GRAPHML + tag)) == p["accpp"][metric], name
            for arm in ("acc", "accpp"):
                for metric in ("nodes", "edges"):
                    values = [p[arm][metric] for p in paired]
                    stats = row[arm][metric]
                    assert math.isclose(statistics.mean(values), stats["mean"])
                    assert math.isclose(statistics.stdev(values) / math.sqrt(len(values)), stats["se"])
        assert sorted(archive.getnames()) == sorted(expected_files)
    return len(expected_files)


def read_effects(data, setting):
    xml = ElementTree.fromstring(data)
    keys = {k.attrib["id"]: k.attrib["attr.name"] for k in xml.findall(GRAPHML + "key")}
    graph = xml.find(GRAPHML + "graph")
    roots = [n.attrib["id"] for n in graph.findall(GRAPHML + "node") if len(ast.literal_eval(n.attrib["id"])) == 2]
    root, = roots
    edges = []
    measurements = 0
    for edge in graph.findall(GRAPHML + "edge"):
        u, v = edge.attrib["source"], edge.attrib["target"]
        effect = None
        if root not in (u, v):
            attrs = {keys[d.attrib["key"]]: d.text for d in edge.findall(GRAPHML + "data")}
            ids = ast.literal_eval(attrs["prompts_appeared"])
            values = ast.literal_eval(attrs["logit_diff"])
            assert len(ids) == len(set(ids)) == len(values)
            assert len(ids) >= (30 if setting == "gpt2-small/ioi" else 15)
            assert all(map(math.isfinite, values))
            effect = statistics.mean(values)
            measurements += len(values)
        edges.append((u, v, effect))
    return root, edges, measurements


def retrieved_components(root, edges, task, cutoff):
    neighbors = defaultdict(set)
    for u, v, effect in edges:
        if effect is None or abs(effect) >= cutoff:
            neighbors[u].add(v)
            neighbors[v].add(u)
    visited = {root}
    pending = [root]
    while pending:
        fresh = neighbors[pending.pop()] - visited
        visited.update(fresh)
        pending.extend(fresh)
    excluded = {"AH bias", "Embedding"}
    if task == "ioi":
        excluded.add("MLP")
    nodes = map(ast.literal_eval, visited)
    return {node[:2] for node in nodes if len(node) == 4 and node[1] not in excluded}


def verify_references():
    summary = load("figure23_progress.json")
    assert summary.keys() == REFERENCES.keys()
    total = 0
    for setting, prefix in REFERENCES.items():
        record = load(f"{prefix}_reference.json")
        assert f"{record['model']}/{record['task']}" == setting
        data = gzip.decompress((STUDY / f"{prefix}_interventions.graphml.gz").read_bytes())
        root, edges, count = read_effects(data, setting)
        assert count == record["edge_prompt_measurements"]
        for arm in ("accpp_0.1", "accpp_0.2", "acc_archived_0_2", "acc_common_0_1"):
            result = record[arm]
            found, reference = (set(map(tuple, result[k])) for k in ("retrieved", "reference"))
            if arm.startswith("accpp"):
                assert hashlib.sha256(data).hexdigest() == result["graph_sha256"]
                assert retrieved_components(root, edges, record["task"], result["threshold"]) == found
            tp = len(found & reference)
            assert (tp, len(found - reference), len(reference - found)) == tuple(result[k] for k in ("tp", "fp", "fn"))
            for metric, expected in (("precision", tp / len(found)), ("recall", tp / len(reference)),
                                     ("f1", 2 * tp / (len(found) + len(reference)))):
                assert math.isclose(expected, result[metric])
            assert all(v == result[k] for k, v in summary[setting][arm].items())
        boundary = load(f"{prefix}_boundary.json")
        assert boundary["n"] == len({r["id"] for r in boundary["records"]}) == len(boundary["records"])
        for method in ("original", "batched"):
            mean = statistics.mean(r[method] for r in boundary["records"])
            assert math.isclose(mean, boundary["signed_mean_" + method], abs_tol=1e-12)
            assert (abs(mean) >= boundary["threshold"]) == boundary["retained"]
        total += count
    return total


def verify_logs():
    with tarfile.open(STUDY / "circuit_run_logs.tar.gz") as archive:
        files = json.load(archive.extractfile("MANIFEST.json"))["files"]
        assert sorted(archive.getnames()) == sorted([*files, "MANIFEST.json"])
        for name, record in files.items():
            data = archive.extractfile(name).read()
            assert len(data) == record["archived_bytes"]
            assert hashlib.sha256(data).hexdigest() == record["archived_sha256"], name
    return len(files)


if __name__ == "__main__":
    print(f"{verify_sizes():,} ACC++ graphs verified across eight paired settings.")
    print(f"Four reference panels verified from {verify_references():,} edge–prompt measurements.")
    print(f"{verify_logs()} execution logs verified.")
