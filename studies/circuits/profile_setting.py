"""Audit the two generators, trace log, saved graphs, and Table 1 statistics for one setting."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean, stdev
import xml.etree.ElementTree as ET

import networkx as nx
import torch

from profile_ioi import completed_range
from trace import MODEL_CONFIGS, ROOT_NODE_LABELS_OLD_COMPAT, create_dataset
from transformer_lens import HookedTransformer


def legacy_dataset(directory, family, task, model, n):
    source = directory / (task + '_dataset.py')
    spec = importlib.util.spec_from_file_location('legacy_' + task, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if task == 'gt':
        years = module.get_valid_years(model.tokenizer, 1000, 1900)
        return module.YearDataset(years,n,model.tokenizer,balanced=True,eos=True,device='cpu',random_seed=0)
    if task == 'gp':
        return module.GenderedPronoun(model, family, device='cpu',prepend_bos=(family=='gemma'))
    return module.IOIDataset(model_family=family,prompt_type='mixed',N=n,tokenizer=model.tokenizer,
                             prepend_bos=(family=='gemma'),seed=0,device='cpu')


def prompt_record(ds, task, i):
    sentence = (ds.good_sentences if task == 'gt' else ds.sentences)[i]
    fields = {'sentence':sentence, 'tokens':ds.toks[i].tolist(),
              'roles':{key:int(value[i]) for key,value in ds.word_idx.items()}}
    if task == 'gt':
        fields['year'] = int(ds.YY_toks[i])
        fields['targets'] = list(map(int,ds.possible_targets_toks))
    else:
        pos,neg = (ds.answers,ds.wrongs) if task=='gp' else (ds.io_tokenIDs,ds.s_tokenIDs)
        fields['positive'],fields['negative'] = int(pos[i]),int(neg[i])
    return fields


def graph_counts(path, root):
    if not path.exists():
        return None
    graph = nx.read_graphml(path,force_multigraph=True)
    xml = ET.parse(path).getroot().find('{*}graph')
    sizes = len(graph),graph.number_of_edges()
    assert graph.is_directed() and str((root,'end')) in graph
    assert sizes == (len(xml.findall('{*}node')),len(xml.findall('{*}edge')))
    return dict(nodes=sizes[0], edges=sizes[1], sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main(args):
    short, task = args.model.split('/')[-1], args.task
    n = 100 if task=='gp' else 256
    stop, logged = completed_range(args.run/'trace.log')
    assert stop == n
    model = HookedTransformer.from_pretrained(args.model,device='cpu')
    config = MODEL_CONFIGS[args.model]
    new,_ = create_dataset(task,model,config,n,0,'cpu')
    old = legacy_dataset(args.acc,config['family'],task,model,n)
    assert len(old) == len(new) == n
    rows = []
    for i in range(n):
        record = prompt_record(old,task,i)
        assert record == prompt_record(new,task,i), (task,i)
        digest = hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
        prefix = f'{short}_{task}_n{n}_{i}_0'
        root = ROOT_NODE_LABELS_OLD_COMPAT[task]
        a = graph_counts(args.acc/'traced_graphs'/short/task/(prefix+'.graphml'),root)
        b = graph_counts(args.run/'graphs'/(prefix+'_dynamic_ig.graphml'),root)
        assert logged.get(i) == ((b['nodes'],b['edges']) if b else None)
        rows.append(dict(id=i,prompt_sha256=digest,acc=a,accpp=b))
    for arm, directory in [('acc', args.acc/'traced_graphs'/short/task), ('accpp', args.run/'graphs')]:
        assert len(list(directory.glob('*.graphml'))) == sum(r[arm] is not None for r in rows)
    pairs = [r for r in rows if r['acc'] and r['accpp']]
    result = dict(model=short,task=task,seed=0,candidates=n,paired=len(pairs),
                  acc_only=[r['id'] for r in rows if r['acc'] and not r['accpp']],
                  accpp_only=[r['id'] for r in rows if r['accpp'] and not r['acc']],
                  prompt_records=rows)
    for arm in ('acc','accpp'):
        result[arm] = {}
        for metric in ('nodes','edges'):
            values = [r[arm][metric] for r in pairs]
            result[arm][metric] = dict(mean=mean(values),se=stdev(values)/len(values)**0.5)
    (args.run/'profile.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k!='prompt_records'})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=MODEL_CONFIGS)
    parser.add_argument('task',choices=['gt','gp','ioi'])
    parser.add_argument('acc',type=Path)
    parser.add_argument('run',type=Path)
    with torch.inference_mode():
        main(parser.parse_args())
