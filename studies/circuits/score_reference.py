"""Score canonical overlap from edge effects for the four released reference settings."""
import argparse
import ast
import csv
import hashlib
import json
import math
import sqlite3
from pathlib import Path

import networkx as nx
import numpy as np
from circuit_comparison import (CANONICAL_METHOD, ELEMS_REMOVE, compute_precision_recall_baselines,
                                get_baseline_circuits, get_circuit_threshold)
from prune_intervention_graphs import ROOT_NODE_LABELS, N_PROMPTS_THRESH


def score(path, model, task, threshold, pruned=None):
    graph = nx.read_graphml(path,force_multigraph=True)
    support,root = N_PROMPTS_THRESH[model,task],ROOT_NODE_LABELS[task]
    selected = nx.MultiDiGraph()
    distances = []
    for u,v,key,e in graph.edges(keys=True,data=True):
        if root not in (u,v):
            ids = ast.literal_eval(e['prompts_appeared'])
            if len(ids) < support:
                continue
            deltas = ast.literal_eval(e['logit_diff'])
            assert len(deltas) == len(ids) and np.isfinite(deltas).all()
            effect = abs(np.mean(deltas))
            distances.append(abs(effect-threshold))
            if effect < threshold:
                continue
        selected.add_edge(u,v,key=key)
    kept = selected.subgraph(nx.node_connected_component(selected.to_undirected(as_view=True),root))
    if pruned:
        check = nx.read_graphml(pruned,force_multigraph=True)
        assert set(kept)==set(check) and set(kept.edges(keys=True))==set(check.edges(keys=True))
    canonical = CANONICAL_METHOD[task][model]
    exclude = ELEMS_REMOVE[task][canonical]
    relevant = {x for x in get_baseline_circuits(model,task)[canonical] if x[1] not in exclude}
    retrieved = {x for x in get_circuit_threshold({str(threshold):kept},threshold) if x[1] not in exclude}
    tp,fp,fn = len(relevant&retrieved),len(retrieved-relevant),len(relevant-retrieved)
    precision,recall = compute_precision_recall_baselines(list(relevant),list(retrieved))
    assert (precision,recall)==(tp/(tp+fp),tp/(tp+fn))
    return dict(threshold=threshold,min_appearances=support,canonical=canonical,tp=tp,fp=fp,fn=fn,
                precision=precision,recall=recall,f1=2*tp/(2*tp+fp+fn),
                retrieved=sorted(retrieved,key=str),reference=sorted(relevant,key=str),
                nearest_cutoff_distance=float(min(distances)),graph_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main(args):
    model,task = args.model,args.task
    n = 100 if task=='gp' else 256
    filename = f'interventions_graph_{model}_{task}_n{n}_0_combined_0.01.graphml'
    old = args.acc/filename
    original = score(old,model,task,0.2)
    with (args.acc/'circuit_comparison'/f'{model}_{task}_0.2.csv').open() as handle:
        for row in csv.DictReader(handle):
            if row['Method B'].startswith('Ours'):
                metric = {'Precision':'precision','Recall':'recall','F1-Score':'f1'}[row['Metric']]
                assert math.isclose(float(row['Value']),original[metric],abs_tol=1e-12)
    result = dict(model=model,task=task,acc_archived_0_2=original,acc_common_0_1=score(old,model,task,0.1))
    if args.run:
        new = args.run/'data'/filename
        for threshold in (0.1,0.2):
            pruned = args.run/'data/combined_graphs_intervention'/model/task/f'{model}_{task}_n{n}_combined_{threshold}.graphml'
            result['accpp_'+str(threshold)] = score(new,model,task,threshold,pruned)
        with sqlite3.connect(args.run/'effects.sqlite') as db:
            result['edge_prompt_measurements'],result['prompts_with_eligible_edges'] = db.execute('SELECT COUNT(*),COUNT(DISTINCT prompt) FROM effects').fetchone()
            result['upstream_function_checks'] = [dict(category=c,original=orig,optimized=opt,prompt=i,upstream=u,downstream=v)
                                                  for c,i,u,v,opt,orig in db.execute('SELECT * FROM checks')]
            if args.full_forward:
                signature = json.loads(db.execute('SELECT fingerprint FROM inputs').fetchone()[0])
                assert len(signature) == 5 and signature[1].split('/')[-1] == model and signature[2] == task
                result['effect_engine'] = 'authors full-model intervention'
                result['batch_size'] = signature[3]
                result['full_forward_batch_checks'] = [
                    dict(category=c, batched=x, singleton=y, prompt=i, upstream=u, downstream=v)
                    for c,i,u,v,x,y in db.execute('SELECT * FROM checks')]
                del result['upstream_function_checks']
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model');p.add_argument('task');p.add_argument('acc',type=Path);p.add_argument('--run',type=Path)
    p.add_argument('--full-forward', action='store_true', help='Label author_effects.py batch versus singleton checks')
    main(p.parse_args())
