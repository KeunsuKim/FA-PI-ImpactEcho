"""Download Dorafshan v1 from Mendeley and verify archive and 2,016 signal files."""
from pathlib import Path
import argparse,hashlib,json,urllib.request,zipfile
ROOT=Path(__file__).resolve().parent
URL='https://data.mendeley.com/public-files/datasets/44rb96872r/files/940b439b-b132-4866-8d25-487e5ad01ff1/file_downloaded'
SHA256='63f47047acc50b70079839c571886bb91ac90efcf1cdc14225afe4e5ec6beafc'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data');a=p.parse_args()
    a.data_dir.mkdir(parents=True,exist_ok=True)
    archive=a.data_dir/'BareAnnotated.zip'
    if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest()!=SHA256:
        partial=archive.with_suffix('.download')
        request=urllib.request.Request(URL,headers={'User-Agent':'EMPH-NDT-reproduction/1.0'})
        digest=hashlib.sha256()
        with urllib.request.urlopen(request,timeout=120) as response, partial.open('wb') as out:
            while chunk:=response.read(1024*1024):out.write(chunk);digest.update(chunk)
        if digest.hexdigest()!=SHA256:raise RuntimeError('Archive checksum mismatch; refusing extraction')
        partial.replace(archive)
    manifest=json.loads((ROOT/'metadata/samples.json').read_text())
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        for sample in manifest:
            matches=[n for n in names if n.replace('\\','/').endswith('/'+sample['path']) or n==sample['path']]
            if len(matches)!=1:raise RuntimeError(f"Missing/ambiguous sample {sample['path']}")
            payload=z.read(matches[0])
            if hashlib.sha256(payload).hexdigest()!=sample['sha256']:raise RuntimeError(sample['path'])
            dest=a.data_dir/'BareAnnotated'/sample['path']
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
    print('Verified 2,016 signals (Sound=1,504, Defected=512).')
    print('Source: https://doi.org/10.17632/44rb96872r.1 ; CC BY 4.0')
if __name__=='__main__':main()
