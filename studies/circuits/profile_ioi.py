"""Pair a completed contiguous range of GPT-2 Small IOI traces with archived ACC graphs."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, stdev

import networkx as nx


def inspect_graph(path):
    graph = nx.read_graphml(path, force_multigraph=True)
    if not graph.is_directed() or "('IO-S direction', 'end')" not in graph:
        raise ValueError(f"Unexpected graph type or IOI root in {path}")
    return {"nodes": len(graph), "edges": graph.number_of_edges(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def completed_range(log):
    text = log.read_text()
    if not re.search(r"^Done\. Graphs saved to ", text, flags=re.MULTILINE):
        raise ValueError("Trace run did not finish")
    ranges = re.findall(r"--- Batch \d+/\d+: prompts (\d+)-(\d+) ---", text)
    stop = 0
    for start, end in ranges:
        if int(start) != stop or int(end) < stop:
            raise ValueError("Expected a contiguous range starting at zero")
        stop = int(end) + 1
    counts = {}
    for pid, n, e in re.findall(r"Prompt (\d+): (\d+) nodes, (\d+) edges", text):
        if int(pid) >= stop or int(pid) in counts:
            raise ValueError("Unexpected or repeated graph ID in trace log")
        counts[int(pid)] = (int(n), int(e))
    return stop, counts


def profile(acc, accpp, agreement, log):
    stop, logged = completed_range(log)
    identity = json.loads(agreement.read_text())
    hashes = identity["prompt_token_role_sha256_by_id"]
    if len(hashes) != identity["generated_prompts"] or len(hashes) != 256 or not 1 <= stop <= 256:
        raise ValueError("Expected the verified 256-prompt generator and a valid range")
    result = {"model": "gpt2-small", "task": "ioi", "seed": 0, "candidate_range": [0, stop],
              "range_convention": "start inclusive, stop exclusive", "prompt_records": []}
    paired = []
    for i in range(stop):
        old = acc / "traced_graphs/gpt2-small/ioi" / f"gpt2-small_ioi_n256_{i}_0.graphml"
        new = accpp / f"gpt2-small_ioi_n256_{i}_0_dynamic_ig.graphml"
        row = {"id": i, "prompt_sha256": hashes[i],
               "acc": inspect_graph(old) if old.is_file() else None,
               "accpp": inspect_graph(new) if new.is_file() else None}
        counts = (row["accpp"]["nodes"], row["accpp"]["edges"]) if row["accpp"] else None
        if counts != logged.get(i):
            raise ValueError(f"Saved graph and completed trace log disagree at {i}")
        result["prompt_records"].append(row)
        if row["acc"] and row["accpp"]:
            paired.append(row)
    result["paired_prompts"] = len(paired)
    if len(paired) < 2:
        raise ValueError("Need at least two verified pairs")
    for arm in ("acc", "accpp"):
        result[arm] = {}
        for metric in ("nodes", "edges"):
            values = [r[arm][metric] for r in paired]
            result[arm][metric] = {"mean": mean(values), "se": stdev(values) / len(values)**0.5}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("acc", "accpp", "agreement", "log"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(profile(args.acc, args.accpp, args.agreement, args.log), indent=2, allow_nan=False))
