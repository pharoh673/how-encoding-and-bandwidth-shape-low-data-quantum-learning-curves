"""Post hoc correction/extension. Read-only project imports; all writes next to this script.
Original strict_per_seed.csv is INVALID: old script fitted the test transform independently.
This runner fits only N raw training features and transforms test with the SAME fitted object.
Checkpoints are one JSON/run, immutable on resume. No VQCs; 10 summed worker-hour hard cap.
"""
from __future__ import annotations
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import sys,time,json,hashlib,argparse,concurrent.futures,traceback
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from qlowdata.utils import load_config,limit_threads
from qlowdata.data import load_dataset,class_permutations,training_indices
from qlowdata.preprocess import Preprocessor
from qlowdata.embeddings import statevectors
from qlowdata.tuning import RunContext,tune_and_fit
limit_threads(1)
CFG=load_config(str(ROOT/'configs/tier1.yaml'))
MODELS=['QSVM-ZZ','QSVM-Angle','RBF-SVM','QKRR-ZZ','QKRR-Angle','RBF-KRR','GBDT','LogReg','MLP']
PANELS=[(s,d) for s in CFG['grid']['datasets'] for d in [4,8]]
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pre(ds,d,X):
    # PCA rank d needs N>d for strict MAGIC; undefined MAGIC-8 N8 is excluded.
    return Preprocessor(ds,d,tuple(CFG['preprocess']['percentiles']),tuple(CFG['preprocess']['target_range'])).fit(X)
def dedup(data):
    p=data['X_pool_raw']; t=data['X_test_raw']; _,ix=np.unique(p,axis=0,return_index=True); _,it=np.unique(t,axis=0,return_index=True)
    ix=np.sort(ix); it=np.sort(it); ps={r.tobytes() for r in np.ascontiguousarray(p[ix])}; it=np.array([j for j in it if t[j].tobytes() not in ps],int)
    return {'X_pool_raw':p[ix],'X_test_raw':t[it],'y_pool':data['y_pool'][ix],'y_test':data['y_test'][it]}, {'pool_original':len(p),'pool_unique':len(ix),'test_original':len(t),'test_retained':len(it),'test_all_duplicate_excess':len(t)-len(np.unique(t,axis=0)),'pool_test_overlap':sum(r.tobytes() in ps for r in t),'label_conflicts_policy':'verified separately; retain first unique row; remove all cross-pool matches from test'}
def worker(task):
    ds,d,N,s,m,variant=task; start=time.perf_counter(); data=load_dataset(CFG,ds,d)
    if variant.startswith('duplicate'):
        data,counts=dedup(data)
    else: counts=None
    idx=training_indices(class_permutations(CFG,ds,d,s,data['y_pool']),N)
    fitraw=data['X_pool_raw'] if variant=='duplicate_pool' else data['X_pool_raw'][idx]
    pp=pre(ds,d,fitraw); Xtr=pp.transform(data['X_pool_raw'][idx]); Xte=pp.transform(data['X_test_raw'])
    cache={}
    def getter(kind,gamma,split):
        key=(kind,float(gamma),split)
        if key not in cache: cache[key]=statevectors(kind,Xtr if split=='pool' else Xte,float(gamma),int(CFG['embeddings']['zz_reps']))
        return cache[key]
    ctx=RunContext(CFG,ds,d,s,N,Xtr,data['y_pool'][idx],Xte,data['y_test'],np.arange(N),getter)
    r=tune_and_fit(ctx,m)['row']
    row=dict(dataset=ds,d=d,N=N,seed=s,model=m,variant=variant,test_auc=r['test_auc'],train_auc=r['train_auc'],config_id=r['selected_config_id'],worker_seconds=time.perf_counter()-start,post_hoc=True,preprocessing='training fit; test transform only',script_sha256=digest(__file__),counts=counts)
    return row

def key(t):return '__'.join(map(str,t))+'.json'
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=8); ap.add_argument('--mode',choices=['extension','duplicates'],default='extension'); args=ap.parse_args()
    folder=OUT/('extension' if args.mode=='extension' else 'duplicate_exclusion'); folder.mkdir(exist_ok=True); cp=folder/'checkpoints';cp.mkdir(exist_ok=True)
    runs=pd.read_parquet(ROOT/'results/tier1/runs_all.parquet'); runs=runs[runs.label_mode=='true']
    tasks=[]
    if args.mode=='extension':
      for ds,d in PANELS:
       for N in CFG['grid']['N']:
        if ds=='magic' and N<=d:continue
        for m in MODELS:
         for s in range(25):tasks.append((ds,d,N,s,m,'strict_corrected'))
    else:
      for d in [4,8]:
       for N in [16,32,128,512]:
        for m in MODELS[:3]:
         for s in range(25):
          for v in ['duplicate_pool','duplicate_strict']:tasks.append(('magic',d,N,s,m,v))
    weights={(r.dataset,int(r.d),int(r.N),int(r.seed),r.model):max(.01,float(r.wall_time_tuning_s+r.wall_time_fit_s)) for r in runs.itertuples()}
    def weight(t): return weights[t[:5][0],t[1],t[2],t[3],t[4]]
    prior=sum(weight(t) for t in tasks)/3600
    existing=[json.loads(p.read_text()) for p in cp.glob('*.json')]
    seconds=sum(r['worker_seconds'] for r in existing); observed_w=sum(weights.get((r['dataset'],r['d'],r['N'],r['seed'],r['model']),1) for r in existing)
    pending=[t for t in tasks if not (cp/key(t)).exists()]
    # Finish the diagnostic cells first so no invalid old strict rows are reused.
    pending.sort(key=lambda t:(not (t[4] in MODELS[:3] and t[2]<=128),t[2],t[4],t[0],t[1],t[3]))
    metadata=dict(status='running',post_hoc=True,total=len(tasks),completed=len(existing),prior_worker_hours=prior,cap_worker_hours=10,excluded='MAGIC d=8 N=8 undefined rank-d PCA; no fallback used',script_sha256=digest(__file__))
    print(json.dumps(metadata),flush=True)
    if prior>10:metadata['status']='STOP_projection_exceeds_cap';(folder/'status.json').write_text(json.dumps(metadata,indent=2));return
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
      for j in range(0,len(pending),args.workers):
        batch=pending[j:j+args.workers]; fs={pool.submit(worker,t):t for t in batch}
        for f in concurrent.futures.as_completed(fs):
          t=fs[f]
          try:r=f.result()
          except Exception as e:
            (folder/'error.txt').write_text(traceback.format_exc()); raise
          dest=cp/key(t);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(dest);seconds+=r['worker_seconds'];observed_w+=weight(t)
        count=len(existing)+min(j+args.workers,len(pending));remaining_weight=sum(weight(t) for t in pending[j+args.workers:]); ratio=seconds/observed_w if observed_w else 1
        # Projection includes preprocessing/circuit construction; no result code is changed.
        projection=(seconds+remaining_weight*ratio)/3600
        metadata.update(completed=count,worker_hours=seconds/3600,projected_worker_hours=projection)
        if count>=200 and projection>10:metadata['status']='STOP_projection_exceeds_cap'
        if seconds>=10*3600:metadata['status']='STOP_cap_reached'
        (folder/'status.json').write_text(json.dumps(metadata,indent=2))
        if count%200<args.workers:print(json.dumps(metadata),flush=True)
        if metadata['status'].startswith('STOP'):break
    rows=[json.loads(p.read_text()) for p in cp.glob('*.json')];pd.DataFrame(rows).drop(columns=['counts'],errors='ignore').to_csv(folder/'runs.csv',index=False)
    if len(rows)==len(tasks): metadata['status']='complete'
    metadata['completed']=len(rows);(folder/'status.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata),flush=True)
if __name__=='__main__':main()
