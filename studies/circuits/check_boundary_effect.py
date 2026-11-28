"""Re-evaluate the edge nearest the scoring cutoff with the upstream full forward."""
import argparse
import ast
import json
import sqlite3
from pathlib import Path

import networkx as nx
import numpy as np
import interventions as author
from trace import create_dataset, MODEL_CONFIGS
from intervention_effects import subset


def main(model_name,task):
    n=100 if task=='gp' else 256
    short=model_name.split('/')[-1]
    db=sqlite3.connect('file:effects.sqlite?mode=ro',uri=True)
    u,v,kind,approx=db.execute("""
        SELECT u,v,kind,AVG(delta) AS effect FROM effects GROUP BY u,v,kind
        ORDER BY ABS(ABS(AVG(delta))-0.1),u,v,kind LIMIT 1
    """).fetchone()
    values=db.execute('SELECT prompt,delta FROM effects WHERE u=? AND v=? AND kind=? ORDER BY prompt',(u,v,kind)).fetchall()
    model=author.HookedTransformer.from_pretrained(model_name,device='cpu')
    dataset,_=create_dataset(task,model,MODEL_CONFIGS[model_name],n,0,'cpu')
    config=author.get_model_config(model,use_numpy_svd=('pythia' in short))
    U,_,VT=author.get_omega_decomposition(model,config,'cpu')
    wq,wk=author.compute_weight_pseudoinverses(model,config,'cpu')
    constants=dict(W_Q_pinv=wq,W_K_pinv=wk,c_d=author.einsum(model.b_Q,wq,'l h d,l h d m->l h m'),
                   c_s=author.einsum(model.b_K,wk,'l h d,l h d m->l h m'))
    records=[]
    for start in range(0,len(values),4):
        chunk=values[start:start+4];ids=[i for i,_ in chunk]
        part=subset(dataset,ids)
        logits,cache=model.run_with_cache(part.toks)
        svs={}
        for local,i in enumerate(ids):
            path=Path('data/traced_graphs',short,task,f'{short}_{task}_n{n}_{i}_0_dynamic_ig.graphml')
            g=nx.read_graphml(path,force_multigraph=True)
            item,=[e for e in g[u][v].values() if e['type']==kind]
            svs[local]=ast.literal_eval(item['svs_used'])
        edge=dict(upstream_node=ast.literal_eval(u),downstream_node=ast.literal_eval(v),type=kind,prompts_appeared=list(range(len(ids))))
        ret=author.run_intervention(model,model_name,config,cache,logits,part,U,VT,constants,edge,svs,'local',False,False,np.random.RandomState(0))
        assert ret[4]==list(range(len(ids)))
        records.extend(dict(id=i,original=float(d),batched=value) for (i,value),d in zip(chunk,ret[1]-ret[0]))
    orig=np.mean([r['original'] for r in records])
    assert np.isfinite(orig) and (abs(orig)>=.1)==(abs(approx)>=.1)
    result=dict(model=short,task=task,upstream=u,downstream=v,kind=kind,n=len(records),
                signed_mean_original=float(orig),signed_mean_batched=approx,threshold=0.1,
                retained=bool(abs(orig)>=.1),maximum_absolute_delta_difference=max(abs(r['original']-r['batched']) for r in records),records=records)
    Path('boundary-check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model');parser.add_argument('task')
    args=parser.parse_args();main(args.model,args.task)
