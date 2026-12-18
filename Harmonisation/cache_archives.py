"""Temporarily cache large Drive ZIPs sequentially on the local SSD."""
import hashlib
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import shutil
import time

ROOT=DATA_ROOT
CACHE=Path(__file__).parent/'cache/archive_cache'

def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    status=json.loads((ROOT/'download_status.json').read_text(encoding='utf-8'))['datasets']
    entries=[]
    for ds,meta in status.items():
        for file in meta['files']:
            if file.endswith('.zip'):
                relative=ds+'/'+file;source=ROOT/relative
                entries.append((relative,source,source.stat()))
    needed=sum(st.st_size for _,_,st in entries)
    if shutil.disk_usage(CACHE).free<needed+8*1024**3:
        raise RuntimeError('Insufficient free SSD space for temporary archive caches plus 8 GiB reserve')
    report=[]
    for relative,source,st in entries:
        key=hashlib.sha256(relative.encode()).hexdigest()[:20]
        dest=CACHE/(key+'.zip');meta=CACHE/(key+'.json')
        fingerprint={'source':relative,'size':st.st_size,'mtime_ns':st.st_mtime_ns}
        if dest.exists() and dest.stat().st_size==st.st_size and meta.exists() and json.loads(meta.read_text())==fingerprint:
            print('Reusing ZIP cache:',relative,flush=True);continue
        start=time.monotonic()
        partial=dest.with_suffix('.partial');progress=dest.with_suffix('.partial.json')
        reusable=partial.exists() and progress.exists() and json.loads(progress.read_text())==fingerprint
        copied=partial.stat().st_size if reusable else 0
        progress.write_text(json.dumps(fingerprint),encoding='utf-8')
        retries=0
        with partial.open('ab' if reusable else 'wb') as dst:
            while copied<st.st_size:
                try:
                    with source.open('rb') as src:
                        src.seek(copied)
                        while copied<st.st_size:
                            chunk=src.read(min(1024*1024,st.st_size-copied))
                            if not chunk:raise OSError('Unexpected end of Drive file')
                            dst.write(chunk);copied+=len(chunk);retries=0
                            if copied%(512*1024*1024)==0:
                                print(f'Caching {relative}: {copied/1024**3:.1f}/{st.st_size/1024**3:.1f} GiB',flush=True)
                except OSError as error:
                    retries+=1;dst.flush()
                    print(f'Drive read retry {retries} at {copied/1024**3:.2f} GiB: {error}',flush=True)
                    if retries>=8:raise
                    time.sleep(2)
        partial.replace(dest)
        meta.write_text(json.dumps(fingerprint),encoding='utf-8')
        report.append({**fingerprint,'seconds':time.monotonic()-start})
        print('Cached ZIP:',relative,flush=True)
    (CACHE/'cache_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':main()
