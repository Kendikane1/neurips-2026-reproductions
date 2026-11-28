"""Recount the eight archived ACC baseline cells in Table 1."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import xml.etree.ElementTree as ET

REVISION = "2a33ff5a878d03cec5efa4986f9db706d397091b"
NS = "{http://graphml.graphdrawing.org/xmlns}"
SETTINGS = [(model, task) for task in ("ioi", "gp", "gt")
            for model in ("gemma-2-2b", "gpt2-small", "pythia-160m")
            if (model, task) != ("gemma-2-2b", "gt")]


def recount(checkout):
    cells = []
    for model, task in SETTINGS:
        directory = f"traced_graphs/{model}/{task}"
        files = subprocess.check_output(
            ["git", "-C", checkout, "ls-tree", "-r", "--name-only", REVISION, directory], text=True
        ).splitlines()
        nodes, edges, ids = [], [], set()
        for path in files:
            # Read immutable Git objects. Each edge element is a separate edge.
            data = subprocess.check_output(["git", "-C", checkout, "show", f"{REVISION}:{path}"])
            graph, = ET.fromstring(data).findall(NS + "graph")
            num_prompts = 100 if task == "gp" else 256
            prefix = f"{model}_{task}_n{num_prompts}_"
            name = Path(path).name
            prompt_id = int(name.removeprefix(prefix).removesuffix("_0.graphml"))
            if name != f"{prefix}{prompt_id}_0.graphml" or prompt_id in ids or not 0 <= prompt_id < num_prompts:
                raise ValueError(f"Unexpected seed, sample size or repeated prompt in {name}")
            ids.add(prompt_id)
            verts = [n.attrib["id"] for n in graph.findall(NS + "node")]
            links = graph.findall(NS + "edge")
            vertices = set(verts)
            if (graph.attrib["edgedefault"] != "directed" or not verts or len(verts) != len(vertices)
                    or any(e.attrib[k] not in vertices for e in links for k in ("source", "target"))):
                raise ValueError(f"Invalid graph in {path}")
            nodes.append(len(verts))
            edges.append(len(links))
        def summary(values):
            return {"mean": statistics.mean(values), "se": statistics.stdev(values) / math.sqrt(len(values))}
        cells.append({"model": model, "task": task, "graphs": len(ids),
                      "nodes": summary(nodes), "edges": summary(edges)})
    return {"scope": "Recount of archived ACC baseline graphs", "repository":
            "https://github.com/gaabrielfranco/pinpointing-attention-causal-communication",
            "revision": REVISION, "cells": cells}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    print(json.dumps(recount(parser.parse_args().checkout), indent=2, allow_nan=False))
