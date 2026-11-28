"""Score support-eligible edges using the released full-model intervention and logits.

This CPU entry point applies no residual restart, factorized projection, endpoint-only
unembedding or cross-edge batching. Each call ablates one typed edge across a slice
of its appearing prompt IDs, preserving the full padded sequence. Run after the
authors' unify_graphs.py in the same directory layout as intervention_effects.py.
"""
import argparse
import ast
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import interventions as author
from intervention_effects import load_inputs, subset
from trace import MODEL_CONFIGS, create_dataset
from prune_intervention_graphs import ROOT_NODE_LABELS


def run(args):
    graph,jobs,files,graph_digest=load_inputs(args)
    db=sqlite3.connect('effects.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS inputs (fingerprint TEXT PRIMARY KEY)')
    db.execute('CREATE TABLE IF NOT EXISTS effects (prompt INTEGER,u TEXT,v TEXT,kind TEXT,delta REAL,PRIMARY KEY(prompt,u,v,kind))')
    db.execute('CREATE TABLE IF NOT EXISTS checks (category TEXT PRIMARY KEY,prompt INTEGER,upstream TEXT,downstream TEXT,optimized REAL,original REAL)')
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity=json.dumps([graph_digest,args.model,args.task,args.batch,digest])
    if db.execute('SELECT COUNT(*) FROM inputs').fetchone()[0]==0:
        db.execute('INSERT INTO inputs VALUES (?)',(identity,));db.commit()
    assert db.execute('SELECT fingerprint FROM inputs').fetchall()==[(identity,)]
    model=author.HookedTransformer.from_pretrained(args.model,device='cpu')
    n=100 if args.task=='gp' else 256
    data,_=create_dataset(args.task,model,MODEL_CONFIGS[args.model],n,0,'cpu')
    config=author.get_model_config(model,use_numpy_svd=('pythia' in args.model))
    U,_,VT=author.get_omega_decomposition(model,config,'cpu')
    wq,wk=author.compute_weight_pseudoinverses(model,config,'cpu')
    constants=dict(W_Q_pinv=wq,W_K_pinv=wk,c_d=author.einsum(model.b_Q,wq,'l h d,l h d m -> l h m'),
                   c_s=author.einsum(model.b_K,wk,'l h d,l h d m -> l h m'))
    rows=defaultdict(dict)
    for idx,items in sorted(jobs.items()):
        per_prompt=nx.read_graphml(files[idx],force_multigraph=True)
        for u,v,key,kind in items:
            found,=[ast.literal_eval(e['svs_used']) for e in per_prompt[u][v].values() if e['type']==kind]
            assert found
            rows[u,v,kind][idx]=found
    ordered=sorted(rows.items())
    print('Eligible edges',len(ordered),'measurements',sum(len(s) for _,s in ordered),flush=True)
    rng=np.random.RandomState(0)
    def original(ids,u,v,typ,svs):
        ds=subset(data,ids)
        logits,cache=model.run_with_cache(ds.toks)
        local=list(range(len(ids)))
        edge=dict(upstream_node=ast.literal_eval(u),downstream_node=ast.literal_eval(v),type=typ,prompts_appeared=local)
        result=author.run_intervention(model,args.model,config,cache,logits,ds,U,VT,constants,edge,
                                       {i:svs[idx] for i,idx in enumerate(ids)},'local',False,False,rng)
        assert result[4]==local and np.isfinite(result[1]-result[0]).all()
        return (result[1]-result[0]).tolist()
    tested={x[0] for x in db.execute('SELECT category FROM checks')}
    for number,((u,v,typ),svs) in enumerate(ordered,1):
        ids=sorted(svs)
        completed=db.execute('SELECT count(*) FROM effects WHERE u=? AND v=? AND kind=?',(u,v,typ)).fetchone()[0]
        if completed==len(ids):continue
        assert completed==0
        source=ast.literal_eval(u)[1]
        category=(source if isinstance(source,str) else 'head')+'/'+typ
        for start in range(0,len(ids),args.batch):
            chunk=ids[start:start+args.batch]
            delta=original(chunk,u,v,typ,svs)
            if category not in tested:
                singleton=original([chunk[0]],u,v,typ,svs)[0]
                # Record the measured batch-size sensitivity, preserving both values.
                db.execute('INSERT INTO checks VALUES (?,?,?,?,?,?)',(category,chunk[0],u,v,delta[0],singleton))
                tested.add(category)
            db.executemany('INSERT INTO effects VALUES (?,?,?,?,?)',[(idx,u,v,typ,value) for idx,value in zip(chunk,delta)])
        db.commit()
        print('committed edge',number,'of',len(ordered),'measurements',db.execute('SELECT COUNT(*) FROM effects').fetchone()[0],flush=True)
    assert db.execute('SELECT COUNT(*) FROM effects').fetchone()[0]==sum(map(len,jobs.values()))
    for u,v,key,e in graph.edges(keys=True,data=True):
        if ROOT_NODE_LABELS[args.task] in (u,v):continue
        out=db.execute('SELECT prompt,delta FROM effects WHERE u=? AND v=? AND kind=? ORDER BY prompt',(u,v,e['type'])).fetchall()
        assert sorted(ast.literal_eval(e['prompts_appeared']))==[i for i,_ in out]
        e.update(upstream_node=u,downstream_node=v,logit_diff=str([x for _,x in out]),prompts_appeared=str([i for i,_ in out]))
    short=args.model.split('/')[-1]
    nx.write_graphml(graph,f'data/interventions_graph_{short}_{args.task}_n{n}_0_combined_0.01.graphml')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['gpt2-small','EleutherAI/pythia-160m'])
    parser.add_argument('task',choices=['gp','ioi','gt'])
    parser.add_argument('--batch',type=int,default=8)
    args=parser.parse_args()
    if args.batch<1:parser.error('--batch must be positive')
    run(args)
