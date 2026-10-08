"""FA-PI Gaussian kernel-width (sigma) sensitivity at N=500 on Dorafshan (manuscript Figure 5).

Sensitivity analysis, not hyperparameter selection: every sigma in the grid is held fixed and
the five fold-specific Softmax models are trained and evaluated on the held-out test set.
Split, folds, fold seeds (42 + fold), training-fold amplitude normalisation, optimiser, epochs
and the minimum-validation-CE checkpoint are the same as in the N=500 FA-PI run of
run_experiments.py. Completed (condition, sigma) units are skipped on rerun.

    python run_bandwidth_sensitivity.py                       # all 13 conditions x 6 sigmas
    python run_bandwidth_sensitivity.py --conditions Clean --sigmas 0.005
"""
import os
os.environ.setdefault('SSQ_PARALLEL','0')
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from emph_ndt.data import ROOT,CONDITIONS,prepare
from emph_ndt import fapi
from run_experiments import split_config

SIGMAS=[0.005,0.01,0.05,0.1,0.5,1.0]
N=500

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    p.add_argument('--sigmas',nargs='+',type=float,choices=SIGMAS,default=SIGMAS)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--cache-dir',type=Path,default=ROOT/'cache')
    p.add_argument('--output',type=Path,default=ROOT/'results'/'paper'/'fapi_bandwidth'/f'n{N:04d}')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Install a driver-compatible PyTorch or use --device cpu.')
    device=torch.device(a.device);torch.set_num_threads(4)
    prepare(a.data_dir,a.cache_dir,a.conditions,['signals'])
    labels=np.load(a.cache_dir/'labels.npy')
    for condition in a.conditions:
        config,cv,test,folds=split_config('FAPI',N,condition,labels,False)
        cfg=fapi.ExperimentConfig(**{k:v for k,v in config.items() if k in fapi.ExperimentConfig.__dataclass_fields__})
        cfg.device=a.device;cfg._num_classes=2
        amp=fapi._amplitude_spectrum(np.load(a.cache_dir/condition/'signals.npy'),N)
        out=a.output/condition;out.mkdir(parents=True,exist_ok=True)
        for sigma in a.sigmas:
            dest=out/f'sigma_{sigma:g}.csv'
            if dest.exists():print('SKIP',dest,flush=True);continue
            hp={'fmax':N,'res':cfg.resolution,'bw':sigma,'weight':cfg.weight_type}
            rows=[]
            for i,(tr,va) in enumerate(folds):
                pi_range=fapi._fit_pi_range(amp[cv[tr]],N)
                model,_=fapi._train_softmax(amp[cv[tr]],labels[cv[tr]],amp[cv[va]],labels[cv[va]],hp,pi_range,cfg,device,cfg.seed+i)
                pred=fapi._softmax_probs(model,amp[test],hp,pi_range,device).argmax(1)
                acc,pre,rec,f1=fapi._metrics(labels[test],pred)
                rows.append(dict(Dataset='Dorafshan',Sigma=sigma,Test_Condition=condition,Fold=i,Test_Acc=100*acc,
                    Test_Precision_Macro=100*pre,Test_Recall_Macro=100*rec,Test_F1_Macro=100*f1,Best_Validation_Loss=model.best_validation_loss))
            pd.DataFrame(rows).to_csv(dest,index=False)
            print(f'COMPLETE {condition} sigma={sigma:g} mean_acc={np.mean([r["Test_Acc"] for r in rows]):.2f}',flush=True)
    (a.output/'runtime.json').write_text(json.dumps({'torch':torch.__version__,'numpy':np.__version__,'device':str(device)},indent=2))
    print('Bandwidth sensitivity complete:',a.output)
if __name__=='__main__':main()
