"""Measure the paper's local Q/K ablations in bounded batches on GPT-2 and Pythia.

Run from the directory containing data/{traced_graphs,combined_graphs}.
The paper experiments directory and pinned tracer src directory must be on PYTHONPATH.
Each completed prompt batch is committed atomically to the run-specific SQLite file.
"""
import argparse
import ast
import copy
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
import interventions as author
from trace import MODEL_CONFIGS, create_dataset
from prune_intervention_graphs import N_PROMPTS_THRESH, ROOT_NODE_LABELS


def subset(data, rows):
    part = copy.copy(data)
    part.N = len(rows)
    for key in ('toks', 'sentences', 'io_tokenIDs', 's_tokenIDs', 'answers', 'wrongs', 'YY_toks'):
        if hasattr(data, key):
            values = getattr(data, key)
            setattr(part, key, values[rows] if torch.is_tensor(values) else [values[i] for i in rows])
    part.word_idx = {key: values[rows] for key, values in data.word_idx.items()}
    assert len(part) == len(rows)
    return part


def load_inputs(args):
    short = args.model.split('/')[-1]
    aggregate, = Path('data/combined_graphs', short, args.task).glob('*_0.01.graphml')
    digest = hashlib.sha256(aggregate.read_bytes())
    graph = nx.read_graphml(aggregate, force_multigraph=True)
    root = ROOT_NODE_LABELS[args.task]
    jobs = defaultdict(list)
    files = {int(p.name.split('_')[3]): p for p in Path('data/traced_graphs', short, args.task).glob('*.graphml')}
    for idx, path in sorted(files.items()):
        digest.update(str(idx).encode() + hashlib.sha256(path.read_bytes()).digest())
    for u, v, key, e in list(graph.edges(keys=True, data=True)):
        if root in (u, v):
            continue
        ids = ast.literal_eval(e['prompts_appeared'])
        assert len(set(ids)) == len(ids)
        if len(ids) < N_PROMPTS_THRESH[short, args.task]:
            graph.remove_edge(u, v, key)
            continue
        for idx in ids:
            jobs[idx].append((u, v, key, e['type']))
    return graph, jobs, files, digest.hexdigest()


def source_signal(cache, model, constants, up, down, typ, i, ds, weights):
    layer, component, dst, src = up
    layer_d, head, dest, source = down
    positions = ds.word_idx
    d, s = positions[dst][i], positions[src][i]
    if isinstance(component, int):
        attention = cache['pattern', layer][i, component, d, s]
        value = cache['v', layer][i, s, component]
        return (attention * value) @ weights['O'][layer, component]
    if component == 'MLP':
        return cache['mlp_out', layer][i, d]
    if component == 'Embedding':
        return cache['resid_pre', 0][i, d]
    if component == 'AH bias':
        return weights['bO'][layer]
    assert component == 'AH offset'
    if model.cfg.positional_embedding_type != 'rotary':
        return constants['c_d' if typ == 'd' else 'c_s'][layer_d, head]
    pos = int(positions[dest if typ == 'd' else source][i])
    rotation = author.get_rotation_matrix(model, pos, 'cpu')
    if typ == 'd':
        return constants['c_d'][layer_d, head] @ (weights['Q'][layer_d, head] @ rotation.T @ constants['W_Q_pinv'][layer_d, head])
    return (constants['W_K_pinv'][layer_d, head].T @ rotation @ weights['K'][layer_d, head].T) @ constants['c_s'][layer_d, head]


def run(args):
    graph, jobs, paths, fingerprint = load_inputs(args)
    db = sqlite3.connect('effects.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS inputs (fingerprint TEXT PRIMARY KEY)')
    db.execute('CREATE TABLE IF NOT EXISTS effects (prompt INTEGER, u TEXT, v TEXT, kind TEXT, delta REAL, PRIMARY KEY(prompt,u,v,kind))')
    db.execute('CREATE TABLE IF NOT EXISTS checks (category TEXT PRIMARY KEY, prompt INTEGER, upstream TEXT, downstream TEXT, optimized REAL, original REAL)')
    identity = json.dumps([args.model, args.task, fingerprint, hashlib.sha256(Path(__file__).read_bytes()).hexdigest()])
    if db.execute('SELECT COUNT(*) FROM inputs').fetchone()[0] == 0:
        db.execute('INSERT INTO inputs VALUES (?)', (identity,))
        db.commit()
    assert db.execute('SELECT fingerprint FROM inputs').fetchall() == [(identity,)]
    model = author.HookedTransformer.from_pretrained(args.model, device='cpu')
    short = args.model.split('/')[-1]
    n = 100 if args.task == 'gp' else 256
    dataset, _ = create_dataset(args.task, model, MODEL_CONFIGS[args.model], n, 0, 'cpu')
    config = author.get_model_config(model, use_numpy_svd=('pythia' in short))
    U, _, VT = author.get_omega_decomposition(model, config, 'cpu')
    wq, wk = author.compute_weight_pseudoinverses(model, config, 'cpu')
    weights = {k:getattr(model, 'W_'+k) for k in ('O','Q','K')}
    weights.update({k:getattr(model, 'b_'+k[1:]) for k in ('bO','bQ','bK')})
    constants = dict(W_Q_pinv=wq, W_K_pinv=wk, c_d=author.einsum(model.b_Q,wq,'l h d, l h d m -> l h m'),
                     c_s=author.einsum(model.b_K,wk,'l h d, l h d m -> l h m'))
    checks = {row[0] for row in db.execute('SELECT category FROM checks')}
    completed = dict(db.execute('SELECT prompt,COUNT(*) FROM effects GROUP BY prompt'))
    pending = [i for i in sorted(jobs) if completed.get(i,0) != len(jobs[i])]
    for offset in range(0, len(pending), 4):
        ids = pending[offset:offset+4]
        ds = subset(dataset, ids)
        logits, cache = model.run_with_cache(ds.toks)
        by_layer = defaultdict(list)
        for i, idx in enumerate(ids):
            g = nx.read_graphml(paths[idx], force_multigraph=True)
            for u,v,key,typ in jobs[idx]:
                svs, = [ast.literal_eval(e['svs_used']) for e in g[u][v].values() if e['type'] == typ]
                assert svs
                up, down = ast.literal_eval(u), ast.literal_eval(v)
                ld, head, dest, src = down
                pos = ds.word_idx[dest if typ == 'd' else src][i]
                source = source_signal(cache, model, constants, up, down, typ, i, ds, weights)
                basis = (U[ld,head] if typ=='d' else VT[ld,head].T)[:,svs]
                signal = (source @ basis) @ basis.T
                signal = (signal-signal.mean()) / cache[f'blocks.{ld}.ln1.hook_scale'][i,pos]
                corrected_input = cache[f'blocks.{ld}.ln1.hook_normalized'][i].clone()
                corrected_input[pos] -= signal
                mat = 'Q' if typ=='d' else 'K'
                projected = F.linear(corrected_input, weights[mat][ld,head].T, weights['b'+mat][ld,head])
                by_layer[ld,typ].append((i,idx,u,v,head,projected,svs))
        for (ld,typ), rows in sorted(by_layer.items()):
            for start in range(0,len(rows),args.batch):
                group = rows[start:start+args.batch]
                ii = [row[0] for row in group]
                heads = [row[4] for row in group]
                projected = torch.stack([row[5] for row in group])
                def hook(x, hook):
                    x[range(len(group)), :, heads, :] = projected
                    return x
                name = f'blocks.{ld}.attn.hook_' + ('q' if typ=='d' else 'k')
                with model.hooks(fwd_hooks=[(name,hook)]):
                    after = model(cache['resid_pre',ld][ii], start_at_layer=ld, stop_at_layer=model.cfg.n_layers)
                part = subset(ds, ii)
                end = part.word_idx['end']
                changed = model.unembed(model.ln_final(after[range(len(group)),end,None,:]))
                clean = logits[ii,end,None,:]
                part.word_idx['end'] = torch.zeros(len(group),dtype=torch.long)
                before, after = author.compute_logit_diff(part, clean, changed, 'cpu')
                delta = (after-before).tolist()
                for row,value in zip(group,delta):
                    i,idx,u,v,head,_,svs = row
                    assert np.isfinite(value)
                    up,down = ast.literal_eval(u),ast.literal_eval(v)
                    category = str(up[1] if isinstance(up[1],str) else 'head')+'/'+typ
                    if category not in checks:
                        sample = subset(ds,[i])
                        orig_logits,orig_cache = model.run_with_cache(sample.toks)
                        edge = dict(upstream_node=up,downstream_node=down,type=typ,prompts_appeared=[0])
                        out = author.run_intervention(model,args.model,config,orig_cache,orig_logits,sample,U,VT,constants,
                                                      edge,{0:svs},'local',False,False,np.random.RandomState(0))
                        original = float((out[1]-out[0])[0])
                        assert abs(value-original)<0.001, (category,idx,value,original)
                        db.execute('INSERT INTO checks VALUES (?,?,?,?,?,?)',(category,idx,u,v,value,original))
                        checks.add(category)
                        del orig_logits,orig_cache
                    db.execute('INSERT INTO effects VALUES (?,?,?,?,?)',(idx,u,v,typ,value))
        db.commit()
        print('committed prompts', ids, 'effects', db.execute('SELECT COUNT(*) FROM effects').fetchone()[0], flush=True)
        del cache,logits
    assert db.execute('SELECT COUNT(*) FROM effects').fetchone()[0] == sum(map(len,jobs.values()))
    for u,v,key,e in graph.edges(keys=True,data=True):
        if ROOT_NODE_LABELS[args.task] in (u,v):
            continue
        records = db.execute('SELECT prompt,delta FROM effects WHERE u=? AND v=? AND kind=? ORDER BY prompt',(u,v,e['type'])).fetchall()
        ids = sorted(ast.literal_eval(e['prompts_appeared']))
        assert ids == [r[0] for r in records]
        e.update(upstream_node=u,downstream_node=v,logit_diff=str([r[1] for r in records]),prompts_appeared=str(ids))
    nx.write_graphml(graph,f'data/interventions_graph_{short}_{args.task}_n{n}_0_combined_0.01.graphml')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['gpt2-small','EleutherAI/pythia-160m'])
    parser.add_argument('task',choices=['ioi','gt','gp'])
    parser.add_argument('--batch',type=int,default=16)
    run(parser.parse_args())
