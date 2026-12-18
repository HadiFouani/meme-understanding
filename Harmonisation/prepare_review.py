"""Create reproducible, label-blind AI review sheets from normalized source records."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import sqlite3
import textwrap
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw, ImageFont, ImageOps
from harmonize import DATASETS, Pipeline

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',default=str(Path(__file__).parent/'cache'))
    parser.add_argument('--data-root',default=str(DATA_ROOT))
    parser.add_argument('--per-source',type=int,default=6)
    parser.add_argument('--output',default=str(Path(__file__).parent/'review'))
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(Path(args.work)/'harmonisation.sqlite')
    args.output=str(out)
    p=Pipeline(args)
    try:
        selected=[]
        for ds in DATASETS:
            rows=db.execute('SELECT data FROM records WHERE ds=?',(ds,))
            # Source-positive, source-negative, unknown buckets. Labels hidden in sheets.
            buckets={0:[],1:[],2:[]}
            for (data,) in rows:
                r=json.loads(data)
                y=r['labels']['identity_hate']
                if y is None:y=r['auxiliary_labels'].get('source_hate')
                if y is None:y=r['phenomena'].get('misogyny')
                if y is None:y=r['labels'].get('offensive')
                if y is None:y=r['auxiliary_labels'].get('islamophobia')
                if y is None:y=r['auxiliary_labels'].get('source_harm')
                if y is None:y=r['labels'].get('toxic')
                if y is None and r['auxiliary_labels'].get('harm_severity') is not None:
                    y=r['auxiliary_labels']['harm_severity']!='not harmful'
                bucket=2 if y is None else int(y)
                score=hashlib.sha256(('review42'+r['id']).encode()).hexdigest()
                buckets[bucket].append((score,r))
            for bucket in buckets:buckets[bucket].sort(key=lambda x:x[0])
            candidates=[]
            while len(candidates)<args.per_source and any(buckets.values()):
                for b in [0,1,2]:
                    if buckets[b] and len(candidates)<args.per_source:candidates.append(buckets[b].pop(0)[1])
            font=ImageFont.truetype('arial.ttf',17)
            header=ImageFont.truetype('arialbd.ttf',22)
            sheet=Image.new('RGB',(1440,1140*((len(candidates)+1)//2)),'white')
            draw=ImageDraw.Draw(sheet)
            for i,r in enumerate(candidates):
                x=(i%2)*720;y=(i//2)*1140
                sample_id=f'{ds}_{i+1:02d}'
                draw.text((x+8,y+8),sample_id,font=header,fill='black')
                try:
                    image=Image.open(io.BytesIO(p.raw_image(r['image'])))
                    image=ImageOps.exif_transpose(image).convert('RGB')
                    image.thumbnail((700,700))
                    sheet.paste(image,(x+8,y+40))
                except Exception as e:draw.text((x+8,y+40),str(e)[:70],font=font,fill='red')
                text='Embedded: '+str(r.get('text') or '[not supplied]')+'\nExternal context: '+str(r.get('context_text') or '[none]')
                wrapped=[]
                for line in text.splitlines():wrapped+=textwrap.wrap(line,width=80) or ['']
                draw.multiline_text((x+8,y+750),'\n'.join(wrapped[:18]),font=font,fill='black',spacing=3)
                selected.append({'sample_id':sample_id,'record_id':r['id'],
                    'image':r['image'],'text':r['text'],'context_text':r['context_text'],
                    'source_dataset':ds,'sampling':'deterministic source-polarity stratification; labels hidden from reviewer'})
            sheet.save(out/f'{ds}.jpg',quality=95)
        (out/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
        print('Created review sheets:',len(selected))
    finally:
        p.db.close();db.close()
        for z in p.zips.values():z.close()

if __name__=='__main__':main()
