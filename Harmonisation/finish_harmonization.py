"""Resume the completed adapters with parallel, checkpointed image validation."""
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import threading
import time
import zipfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from PIL import Image, ImageOps
from harmonize import Pipeline, DATASETS, dumps, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',default=str(DATA_ROOT))
    parser.add_argument('--output',default=str(DATA_ROOT / 'MEME DATASET HARMONISED'))
    parser.add_argument('--work',default=str(Path(__file__).parent/'cache'))
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if not 1<=args.workers<=12:parser.error('--workers must be between 1 and 12')
    p=Pipeline(args)
    completed={r[0] for r in p.db.execute('SELECT ds FROM stages')}
    if completed!=set(DATASETS):raise RuntimeError('Run harmonize.py first; some adapters are incomplete')
    if not p.db.execute("SELECT 1 FROM sqlite_master WHERE name='needed_assets'").fetchone():
        raise RuntimeError('Missing referenced-asset index; run harmonize.py first')
    stores=[];lock=threading.Lock();local=threading.local()
    def process(loc):
        if not hasattr(local,'archives'):
            local.archives=OrderedDict()
            with lock:stores.append(local.archives)
        locator=json.loads(loc)
        status,pixel,dhash,width,height,error='valid',None,None,None,None,None
        phase='read'
        try:
            if isinstance(locator,str):raw=(p.root/locator).read_bytes()
            else:
                relative=locator['archive']
                cached=p.local/'archive_cache'/(sha(relative)[:20]+'.zip')
                path=str(cached) if cached.exists() else str(p.root/relative)
                if path not in local.archives:
                    local.archives[path]=zipfile.ZipFile(path)
                    if len(local.archives)>2:local.archives.popitem(last=False)[1].close()
                local.archives.move_to_end(path)
                raw=local.archives[path].read(locator['member'])
            phase='decode'
            with Image.open(io.BytesIO(raw)) as original:
                im=ImageOps.exif_transpose(original).convert('RGB');im.load()
                width,height=im.size;pixel=sha(f'{width}x{height}:'.encode()+im.tobytes())
                pixels=list(im.convert('L').resize((9,8)).getdata())
                bits=[pixels[y*9+x]>pixels[y*9+x+1] for y in range(8) for x in range(8)]
                dhash=f'{sum(int(v)<<i for i,v in enumerate(bits)):016x}'
        except Exception as e:
            status='missing' if isinstance(e,FileNotFoundError) else 'io_error' if phase=='read' else 'unreadable'
            error=f'{type(e).__name__}: {e}'[:800]
        return loc,status,pixel,dhash,width,height,error
    total=p.db.execute('SELECT COUNT(*) FROM needed_assets').fetchone()[0]
    done=p.db.execute("SELECT COUNT(*) FROM needed_assets n JOIN assets a ON n.loc=a.loc WHERE a.pixel IS NOT NULL OR a.status IN ('missing','unreadable')").fetchone()[0]
    cursor=p.db.execute("SELECT n.loc FROM needed_assets n LEFT JOIN assets a ON n.loc=a.loc WHERE a.pixel IS NULL AND (a.status IS NULL OR a.status IN ('valid','io_error')) ORDER BY n.loc")
    started=time.monotonic();processed=0
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while rows:=cursor.fetchmany(512):
                for loc,status,pixel,dhash,width,height,error in pool.map(process,[r[0] for r in rows]):
                    p.db.execute('''INSERT INTO assets(loc,status,pixel,dhash,width,height,error) VALUES(?,?,?,?,?,?,?)
                        ON CONFLICT(loc) DO UPDATE SET status=excluded.status,pixel=excluded.pixel,dhash=excluded.dhash,
                        width=excluded.width,height=excluded.height,error=excluded.error''',
                        (loc,status,pixel,dhash,width,height,error))
                    done+=1;processed+=1
                p.db.commit()
                print(f'Validated/hashed {done}/{total}; {processed/max(time.monotonic()-started,0.001):.1f} images/s',flush=True)
        print('Building exact image/context groups...',flush=True)
        p.db.execute('CREATE INDEX IF NOT EXISTS content_pixel ON content_groups(pixel)')
        p.group()
        print('Writing harmonized files...',flush=True)
        p.export()
    finally:
        p.db.commit();p.db.close()
        for archives in stores:
            for z in archives.values():z.close()
        for z in p.zips.values():z.close()


if __name__=='__main__':main()
