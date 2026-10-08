import os
os.environ.setdefault('SSQ_PARALLEL','0')
from pathlib import Path
import argparse
from emph_ndt.data import ROOT,CONDITIONS,prepare
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Generate paper noise and cached CWT magnitude features. Can resume.')
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--cache-dir',type=Path,default=ROOT/'cache')
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    p.add_argument('--representations',nargs='+',choices=['signals','magnitude'],default=['signals','magnitude'])
    a=p.parse_args();prepare(a.data_dir,a.cache_dir,a.conditions,a.representations)
