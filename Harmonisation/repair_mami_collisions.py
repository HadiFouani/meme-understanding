"""Resolve same-name train/test images, verifying the ten assets from local ZIP."""
import argparse
import io
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import zipfile
from PIL import Image,ImageOps
from harmonize import Pipeline,dumps,sha,merge

def main():
    args=argparse.Namespace(data_root=str(DATA_ROOT),
        output=str(DATA_ROOT / 'MEME DATASET HARMONISED'),work=str(Path(__file__).parent/'cache'))
    p=Pipeline(args);ds='MAMI'
    names=[r[0] for r in p.db.execute("SELECT name FROM assets WHERE ds='MAMI' GROUP BY name HAVING COUNT(*)>1")]
    for name in names:
        old=p.db.execute('SELECT data FROM records WHERE ds=? AND rkey=?',(ds,name)).fetchone()
        if old:
            gid=json.loads(old[0])['canonical_id']
            group=json.loads(p.db.execute('SELECT data FROM content_groups WHERE id=?',(gid,)).fetchone()[0])
            if any(ref['source_dataset']!='MAMI' for ref in group['ref']):
                raise ValueError('Mixed-source group needs explicit reconstruction')
            p.db.execute('DELETE FROM content_groups WHERE id=?',(gid,))
            p.db.execute('DELETE FROM records WHERE ds=? AND rkey=?',(ds,name))
            p.db.execute('DELETE FROM links WHERE ds=? AND rkey=?',(ds,name))
    p.load_MAMI();p.db.commit()
    cached=p.local/'archive_cache'/(sha('MAMI/archives/MAMI_2022_images.zip')[:20]+'.zip')
    if not cached.exists():raise ValueError('The verified local MAMI ZIP cache is required')
    with zipfile.ZipFile(cached) as z:
        for name in names:
            for (loc,) in p.db.execute('SELECT loc FROM assets WHERE ds=? AND name=?',(ds,name)):
                locator=json.loads(loc)
                with Image.open(io.BytesIO(z.read(locator['member']))) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');im.load()
                    w,h=im.size;pixel=sha(f'{w}x{h}:'.encode()+im.tobytes())
                p.db.execute('UPDATE assets SET pixel=?,status="valid",error=NULL,width=?,height=? WHERE loc=?',(pixel,w,h,loc))
                p.db.execute('INSERT OR REPLACE INTO asset_evidence VALUES(?,?,?,?)',(loc,pixel,'fresh_decoded_pixels','fresh_decode_collision_check'))
    for name in names:
        for split in ['train','test']:
            key=split+'/'+name
            r=json.loads(p.db.execute('SELECT data FROM records WHERE ds=? AND rkey=?',(ds,key)).fetchone()[0])
            fingerprint=p.db.execute('SELECT fingerprint FROM asset_evidence WHERE loc=?',(dumps(r['image']),)).fetchone()[0]
            gid='meme_'+sha(dumps([fingerprint,r['context_text']]))[:24]
            r.update(canonical_id=gid,duplicate_group_id=gid,image_group_id='image_'+fingerprint[:24],
                     deduplication_evidence='fresh_decoded_pixels',
                     image_validation={'status':'valid','error':None,'evidence':'fresh_decode_collision_check','full_fresh_scan':False})
            r['annotation']['unresolved_reasons'].append('Filename collides across official partitions; image resolved by partition, never filename alone.')
            for ref in r['ref']:ref['original_id']=ref['original_annotations']['file_name']
            p.db.execute('UPDATE records SET data=? WHERE ds=? AND rkey=?',(dumps(r),ds,key))
            old=p.db.execute('SELECT data FROM content_groups WHERE id=?',(gid,)).fetchone()
            joined=merge(json.loads(old[0]),r) if old else r
            joined['id']=gid
            p.db.execute('INSERT OR REPLACE INTO content_groups VALUES(?,?,?,?)',(gid,fingerprint,r['context_text'],dumps(joined)))
            p.db.execute('INSERT OR REPLACE INTO links VALUES(?,?,?)',(ds,key,gid))
    p.db.commit();p.export();p.db.close()
    for z in p.zips.values():z.close()
    print('Separated train/test filename collisions:',len(names))

if __name__=='__main__':main()
