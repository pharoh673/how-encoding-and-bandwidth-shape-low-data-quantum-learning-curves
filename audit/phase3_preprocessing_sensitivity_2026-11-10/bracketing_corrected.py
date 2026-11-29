import sys,json,concurrent.futures
from pathlib import Path
import numpy as np
ROOT=Path.cwd(); sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'audit/phase3_preprocessing_sensitivity_2026-11-10'))
from run_extension import CFG,load_dataset,class_permutations,training_indices,Preprocessor,RunContext,statevectors,tune_and_fit,digest
MODELS=['QSVM-ZZ','QSVM-Angle','RBF-SVM']; PANELS=[('hidden_manifold',4),('hidden_manifold',8),('two_curves',4),('two_curves',8),('magic',4),('magic',8)]; NS={'hidden_manifold':[8,16,32,128],'two_curves':[8,16,32,128],'magic':[16,32,128]}; Ms=[64,256,1024]
def worker(t):
 M,ds,d,N,s,m=t; data=load_dataset(CFG,ds,d); rng=np.random.default_rng(np.random.SeedSequence([int(CFG['base_seed']),int(CFG['datasets'][ds]['id']),d,s,991])); midx=rng.permutation(len(data['X_pool_raw']))[:M]; pp=Preprocessor(ds,d,tuple(CFG['preprocess']['percentiles']),tuple(CFG['preprocess']['target_range'])).fit(data['X_pool_raw'][midx]); idx=training_indices(class_permutations(CFG,ds,d,s,data['y_pool']),N); Xtr=pp.transform(data['X_pool_raw'][idx]); Xte=pp.transform(data['X_test_raw']); cache={}
 def getter(kind,gamma,split):
  k=(kind,float(gamma),split)
  if k not in cache: cache[k]=statevectors(kind,Xtr if split=='pool' else Xte,float(gamma),int(CFG['embeddings']['zz_reps']))
  return cache[k]
 ctx=RunContext(CFG,ds,d,s,N,Xtr,data['y_pool'][idx],Xte,data['y_test'],np.arange(N),getter); row=tune_and_fit(ctx,m)['row']; return dict(M=M,dataset=ds,d=d,N=N,seed=s,model=m,test_auc=row['test_auc'],train_auc=row['train_auc'],config_id=row['selected_config_id'],post_hoc=True,preprocessing=f'M={M} unlabeled pool fit; test transform only',script_sha256=digest(__file__))
def main():
 out=ROOT/'audit/phase3_preprocessing_sensitivity_2026-11-10/bracketing_corrected'; cp=out/'checkpoints';cp.mkdir(parents=True,exist_ok=True); tasks=[(M,ds,d,N,s,m) for M in Ms for ds,d in PANELS for N in NS[ds] if not(ds=='magic' and N<=d) for s in range(25) for m in MODELS]; fn=lambda t:'__'.join(map(str,t))+'.json'; pend=[t for t in tasks if not(cp/fn(t)).exists()]
 with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
  fs={ex.submit(worker,t):t for t in pend}
  for i,f in enumerate(concurrent.futures.as_completed(fs),1): (cp/fn(fs[f])).write_text(json.dumps(f.result())); print(i,flush=True) if i%200==0 else None
 rows=[json.loads(p.read_text()) for p in cp.glob('*.json')]; import pandas as pd; pd.DataFrame(rows).to_csv(out/'runs.csv',index=False); (out/'status.json').write_text(json.dumps({'status':'complete' if len(rows)==len(tasks) else 'partial','total':len(tasks),'completed':len(rows),'post_hoc':True},indent=2)); print(len(rows),len(tasks))
if __name__=='__main__': main()
