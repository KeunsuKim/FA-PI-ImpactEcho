"""Run the public-data (Dorafshan) paper experiments: FA-PI, FFT, Smoothed FFT and CWT-magnitude Softmax.

Smoke-test outputs are written separately and are never paper results."""
import os
os.environ.setdefault('SSQ_PARALLEL','0')
from pathlib import Path
from types import SimpleNamespace
import argparse,json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from emph_ndt.data import ROOT,CONDITIONS,prepare
from emph_ndt import fapi,fft

def split_config(method,n,condition,labels,smoke):
    meta=ROOT/'metadata'/method
    if method in ['FAPI','FFT']:meta=meta/f'n{n:04d}'
    cfg=json.loads((meta/'config.json').read_text())
    with np.load(meta/'split.npz') as s:cv=s['selected_cv_idx'];test=s['test_idx']
    if smoke:
        ids=np.r_[np.flatnonzero(labels==0)[:24],np.flatnonzero(labels==1)[:24]]
        cv,test=train_test_split(ids,test_size=.3,stratify=labels[ids],random_state=42)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(cv,labels[cv]))
    return cfg,cv,test,folds

def save_probabilities(probabilities,labels,test,out,model):
    from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
    rows=[]
    for i,p in enumerate(probabilities):
        pred=p.argmax(1);truth=labels[test]
        rows.append(dict(Model=model,Fold=i,Test_Acc=100*accuracy_score(truth,pred),
            Test_Precision_Macro=100*precision_score(truth,pred,average='macro',zero_division=0),
            Test_Recall_Macro=100*recall_score(truth,pred,average='macro',zero_division=0),
            Test_F1_Macro=100*f1_score(truth,pred,average='macro',zero_division=0)))
    pd.DataFrame(rows).to_csv(out/'fold_results.csv',index=False)
    ensemble=np.mean(probabilities,axis=0).argmax(1)
    return dict(Model=model,Accuracy=np.mean([r['Test_Acc'] for r in rows]),
        Fold_SD=np.std([r['Test_Acc'] for r in rows]),Ensemble_Accuracy=100*accuracy_score(labels[test],ensemble))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=['fapi','fft','cwt'],default=['fapi','fft','cwt'])
    p.add_argument('--n-values',nargs='+',type=int,choices=[200,300,400,500,600,1000],default=[500])
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--cache-dir',type=Path,default=ROOT/'cache')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke-test',action='store_true',help='48 real samples, 1 epoch, reduced Fourier grid; NOT paper results')
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Install a driver-compatible PyTorch or use --device cpu.')
    device=torch.device(a.device);torch.set_num_threads(4)
    outroot=a.output/('smoke_test' if a.smoke_test else 'paper')
    outroot.mkdir(parents=True,exist_ok=True)
    (outroot/'runtime.json').write_text(json.dumps({'torch':torch.__version__,'numpy':np.__version__,'device':str(device),'smoke_test':a.smoke_test},indent=2))
    # Signals are cheap to prepare and validated against the published file manifest.
    prepare(a.data_dir,a.cache_dir,a.conditions,['signals'])
    labels=np.load(a.cache_dir/'labels.npy')
    for method in a.models:
        for n in (a.n_values if method in ['fapi','fft'] else [500]):
            for condition in a.conditions:
                out=outroot/method/(f'n{n:04d}' if method in ['fapi','fft'] else 'all')/condition
                if (out/'summary.csv').exists():print('SKIP',out,flush=True);continue
                out.mkdir(parents=True,exist_ok=True)
                config,cv,test,folds=split_config(method.upper(),n,condition,labels,a.smoke_test)
                np.savez(out/'split.npz',selected_cv_idx=cv,test_idx=test)
                np.savez(out/'cv_folds.npz',**{f'{part}_{i}':cv[idx] for i,pair in enumerate(folds) for part,idx in zip(['train','validation'],pair)})
                print('START',method,n,condition,flush=True)
                if method in ['fapi','fft']:
                    cls=fapi.ExperimentConfig if method=='fapi' else fft.FFTExperimentConfig
                    cfg=cls(**{k:v for k,v in config.items() if k in cls.__dataclass_fields__})
                    cfg.include_svm=False;cfg.device=a.device;cfg._num_classes=2;cfg._result_dataset_name='Dorafshan';cfg._audit_dir=out
                    if a.smoke_test:
                        cfg.epochs=1;cfg.fmax_grid=[20]
                        if method=='fapi':cfg.bandwidth_grid=[.01];cfg.resolution=10
                        else:cfg.smoothing_sigma_grid=[.5]
                    sig=np.load(a.cache_dir/condition/'signals.npy');cutoff=cfg.fmax_grid[0]
                    mode=('Clean',None) if condition=='Clean' else (condition.rsplit('_',1)[0],int(condition.rsplit('_',1)[1][:-2]))
                    amp=fapi._amplitude_spectrum(sig,cutoff) if method=='fapi' else fft._amplitude(sig,cutoff)
                    tests={mode:amp[test]}
                    if method=='fapi':hp,fold,summary=fapi._fit_and_evaluate(amp,tests,labels,cv,test,folds,cfg,device,out,condition,1.)
                    else:hp,fold,summary=fft._fit_evaluate(amp,tests,labels,cv,test,folds,cfg,SimpleNamespace(num_classes=2),out,condition,1.)
                    pd.DataFrame(hp).to_csv(out/'selected_hyperparameters.csv',index=False)
                    pd.DataFrame(fold).to_csv(out/'fold_results.csv',index=False)
                    table=pd.DataFrame(summary).rename(columns={'Fold_Test_Acc_Mean':'Accuracy','Fold_Test_Acc_Std':'Fold_SD','Ensemble_Test_Acc':'Ensemble_Accuracy'})
                else:
                    from emph_ndt import cwt
                    cache=a.cache_dir/condition/'magnitude.npy'
                    if cache.exists():features=np.load(cache,mmap_mode='r')
                    elif not a.smoke_test:
                        prepare(a.data_dir,a.cache_dir,[condition],['magnitude']);features=np.load(cache,mmap_mode='r')
                    else:
                        from emph_ndt.data import cwt_magnitude
                        signals=np.load(a.cache_dir/condition/'signals.npy')
                        features=np.zeros((len(labels),50176),dtype=np.float32)
                        for idx in np.r_[cv,test]:features[idx]=cwt_magnitude(signals[idx]).ravel()
                    cfg=cwt.CWTSoftmaxConfig(**{k:v for k,v in config.items() if k in cwt.CWTSoftmaxConfig.__dataclass_fields__})
                    if a.smoke_test:cfg.epochs=1
                    probabilities=[]
                    for i,(tr,va) in enumerate(folds):
                        m,h,loss,epoch=cwt._train(features[cv[tr]],labels[cv[tr]],features[cv[va]],labels[cv[va]],cfg,2,42+i,device)
                        h.to_csv(out/f'validation_history_fold{i}.csv',index=False)
                        torch.save({'state_dict':m.state_dict(),'best_val_loss':loss,'best_epoch':epoch},out/f'fold{i}.pt')
                        probabilities.append(cwt._probabilities(m,features[test],device))
                    table=pd.DataFrame([save_probabilities(probabilities,labels,test,out,'CWT-Softmax-Magnitude')])
                    del features
                table['Dataset']='Dorafshan';table['Test_Condition']=condition
                table['N']=n if method in ['fapi','fft'] else np.nan
                table['Smoke_Test']=a.smoke_test
                (out/'config.json').write_text(json.dumps(vars(cfg),default=str,indent=2))
                table.to_csv(out/'summary.csv',index=False)
                print('COMPLETE',method,n,condition,flush=True)
    print('Requested experiments complete.')
if __name__=='__main__':main()
