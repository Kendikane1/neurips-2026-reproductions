"""CPU-only grouped refit. Run from isolated directory with src, inputs, SHA256SUMS."""
import modal, subprocess, hashlib, time, json, sys
from pathlib import Path
models=("Qwen3-8B","Olmo-3-7B-Think","Phi-4-reasoning","GPT-OSS-20B")
app=modal.App('neurips26-thinking-tokens-refit')
out=modal.Volume.from_name('neurips26-thinking-results-v1',create_if_missing=True)
image=(modal.Image.debian_slim(python_version='3.11').pip_install('numpy==2.4.6','scipy==1.17.1','scikit-learn==1.9.1','joblib==1.6.0','threadpoolctl==3.8.0')
       .env({'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'}))
for name in ['src/score.py','src/score_pools.py','src/verify_pools.py','SHA256SUMS']+['inputs/'+m+'.npz' for m in models]:
    image=image.add_local_file(name,'/study/'+name)
@app.function(image=image,cpu=(2,4),memory=(6144,8192),max_containers=4,timeout=1800,retries=0,scaledown_window=2,volumes={'/results':out})
def fit(m,attempt):
    assert m in models and attempt in ('refit01','refit02')
    t=time.monotonic()
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    root=Path('/study')
    dest=Path('/results')/attempt/m
    dest.mkdir(parents=True,exist_ok=False)
    hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        code,name=line.split()
        if name.startswith('src/') or name=='inputs/'+m+'.npz':
            assert sha(root/name)==code
            hashes[name]=code
    assert len(hashes)==4
    metric=dest/(m+'-metrics.json')
    pred=dest/(m+'-oof.npz')
    cmds=[['src/score_pools.py','inputs/'+m+'.npz','--model',m,'--output',str(metric),'--predictions',str(pred)],['src/verify_pools.py',str(metric),str(pred),'--intervals']]
    with (dest/'run.log').open('x') as f:
        try:
            for cmd in cmds:
                print(m,cmd[0],flush=True)
                print(cmd,file=f,flush=True)
                subprocess.run([sys.executable,*cmd],cwd=root,check=True,stdout=f,stderr=subprocess.STDOUT)
                out.commit()
        finally: f.flush();out.commit()
    record=dict(model=m,attempt=attempt,elapsed_s=time.monotonic()-t,inputs=hashes,outputs={p.name:sha(p) for p in (metric,pred,dest/'run.log')},packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines(),python=sys.version)
    (dest/'receipt.json').write_text(json.dumps(record,indent=2)+'\n')
    out.commit()
    print(m,'verified',record['elapsed_s'],flush=True)
    return m
@app.function(timeout=2200,cpu=(0.125,1),memory=(512,1024),retries=0,scaledown_window=2)
def coordinate(attempt):
    r=list(fit.starmap([(m,attempt) for m in models],return_exceptions=True))
    print(r,flush=True)
    assert r==list(models)
    return r
@app.local_entrypoint()
def main(attempt:str='refit01'):
    print(coordinate.remote(attempt))
