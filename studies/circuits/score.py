"""Count nodes and multiedges for matched GPT-2 Small IOI GraphML traces."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import networkx as nx


def compare(manifest):
    seen_ids, seen_files = set(), set()
    counts = {arm: {"nodes": [], "edges": []} for arm in ("acc", "accpp")}
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            prompt_id = row["prompt_id"].strip()
            if not prompt_id or prompt_id in seen_ids:
                raise ValueError("Expected one distinct prompt ID per pair")
            seen_ids.add(prompt_id)
            for arm, metrics in counts.items():
                path = (manifest.parent / row[arm]).resolve(strict=True)
                if path in seen_files:
                    raise ValueError(f"Graph file reused: {path}")
                seen_files.add(path)
                graph = nx.read_graphml(path, force_multigraph=True)
                if not graph.number_of_nodes():
                    raise ValueError(f"Empty graph: {path}")
                metrics["nodes"].append(graph.number_of_nodes())
                metrics["edges"].append(graph.number_of_edges())
    n = len(seen_ids)
    if n < 2:
        raise ValueError("Need at least two matched prompts for a standard error")
    arms = {arm: {key: {"mean": statistics.mean(values), "se": statistics.stdev(values) / math.sqrt(n)}
                  for key, values in metrics.items()} for arm, metrics in counts.items()}
    return {"scope": "GPT-2 Small IOI graph sizes only", "paired_prompts": n, "methods": arms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV columns prompt_id,acc,accpp")
    print(json.dumps(compare(parser.parse_args().manifest), indent=2))
