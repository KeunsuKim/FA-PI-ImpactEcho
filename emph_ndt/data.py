"""Deterministic sample order, paper noise and CWT-magnitude preparation."""
from pathlib import Path
import hashlib,json,os
import numpy as np
from PIL import Image
from .noise import gaussian_noise_one,generate_harmonic_noise
ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=['Clean']+[f'{m}_{s}dB' for m in ['Gaussian','Harmonic','Harmonic_Gaussian'] for s in [0,5,10,20]]

def read_signal(path):
    rows=[]
    for line in path.read_text(errors='replace').splitlines():
        fields=line.split()
        if len(fields)<2:continue
        try:float(fields[0]);rows.append(float(fields[1]))
        except ValueError:continue
    if len(rows)!=2000:raise ValueError(f'{path}: expected 2000 samples')
    return np.asarray(rows,dtype=np.float32)

def clean_signals(data_dir):
    manifest=json.loads((ROOT/'metadata/samples.json').read_text())
    signals=[]
    for entry in manifest:
        p=data_dir/'BareAnnotated'/entry['path']
        if not p.exists():raise FileNotFoundError(f'{p}; run python download_data.py first')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError(f'Wrong input: {p}')
        signals.append(read_signal(p))
    return np.stack(signals),np.array([e['label'] for e in manifest],dtype=np.int64)

def noisy(signals,condition):
    if condition=='Clean':return signals
    mode,snr=condition.rsplit('_',1);snr=int(snr.removesuffix('dB'))
    return np.stack([gaussian_noise_one(x,snr,np.random.default_rng(i)) if mode=='Gaussian' else
        generate_harmonic_noise(x,snr,np.random.RandomState(i),beta=1. if mode=='Harmonic_Gaussian' else 0.)
        for i,x in enumerate(signals)]).astype(np.float32)

def cwt_magnitude(signal):
    from ssqueezepy import cwt
    coef,_=cwt(np.asarray(signal,dtype=np.float64),'gmw')
    mag=np.abs(coef);mag=mag/(float(mag.max())+1e-12)
    return np.asarray(Image.fromarray(mag.astype(np.float32)).resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)

def prepare(data_dir,cache_dir,conditions,representations):
    os.environ.setdefault("NUMBA_CACHE_DIR",str(cache_dir/"numba"))
    clean,labels=clean_signals(data_dir);cache_dir.mkdir(parents=True,exist_ok=True)
    np.save(cache_dir/'labels.npy',labels)
    for condition in conditions:
        dest=cache_dir/condition;dest.mkdir(exist_ok=True)
        sig=noisy(clean,condition)
        if not (dest/'signals.npy').exists():np.save(dest/'signals.npy',sig)
        path=dest/'magnitude.npy'
        if 'magnitude' in representations and not path.exists():
            partial=path.with_suffix('.partial.npy')
            array=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(clean),50176))
            for i,x in enumerate(sig):
                array[i]=cwt_magnitude(x).ravel()
                if (i+1)%250==0:print(condition,i+1,'/',len(clean),flush=True)
            array.flush();del array
            partial.replace(path)
        print('Prepared:',condition,flush=True)
