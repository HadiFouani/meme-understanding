"""Lossless source adapters, exact image grouping and schema/coverage exports.

Run with the repaired project interpreter. Staging/checkpoints stay on local SSD;
only final JSONL/reports go to the requested Google Drive destination.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import re
import sqlite3
import sys
import time
import zipfile
from uuid import uuid4

from PIL import Image, ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parent))
from annotate_local import LABELS, PHENOMENA, IDENTITIES, ATTACKS, missing

VERSION = 'harmonisation_v1.0'
DATASETS = ['FHM_FHM-FG', 'MAMI', 'PrideMM', 'ToxicTAGS', 'CrisisHateMM',
            'MIMIC', 'MMHS150K', 'HatReD', 'HarMeme', 'MultiOFF', 'GuardHarMem']
PAPERS = dict(zip(DATASETS, [
 'https://arxiv.org/abs/2005.04790', 'https://aclanthology.org/2022.semeval-1.74/',
 'https://aclanthology.org/2024.emnlp-main.959/', 'https://arxiv.org/abs/2508.04166',
 'https://aclanthology.org/2024.case-1.31/', 'https://arxiv.org/abs/2412.00681',
 'https://arxiv.org/abs/1910.03814', 'https://arxiv.org/abs/2305.17678',
 'https://aclanthology.org/2021.findings-acl.246/', 'https://aclanthology.org/2020.trac-1.6/',
 'https://doi.org/10.1007/s13278-025-01475-2']))
DOMAINS = dict(zip(DATASETS, ['generic', 'women', 'lgbtq', 'generic', 'russia_ukraine',
                            'anti_muslim', 'generic', 'generic', 'covid19', 'generic', 'mixed_harm']))
SUFFIXES = {'.jpg','.jpeg','.png','.jpe','.jfif','.gif','.webp','.bmp','.tif','.tiff','.svg'}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def clean(text):
    if text is None:
        return None
    # No removal of slurs, punctuation, emojis, negation, quotes or context.
    return re.sub(r'\s+', ' ', str(text).replace('\x00', ' ')).strip() or None


def split_of(source):
    name = PurePosixPath(source).name.lower()
    if 'test' in name: return 'test'
    if 'val' in name or 'dev' in name: return 'val'
    if 'train' in name: return 'train'
    return 'unassigned'


def jsonlines(data):
    for i, line in enumerate(data.decode('utf-8-sig').splitlines(), 1):
        if line.strip(): yield i, json.loads(line)


def csvrows(data, literal_quotes=False):
    text = data.decode('utf-8-sig')
    delimiter = '\t' if '\t' in text.splitlines()[0] else ','
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter,
                            quoting=csv.QUOTE_NONE if literal_quotes else csv.QUOTE_MINIMAL)
    for i, row in enumerate(reader, 2):
        if None in row: raise ValueError(f'Malformed delimited row {i}')
        yield i, row


def jsonmap(stream):
    """Incremental top-level JSON object parser; never loads all MMHS annotations."""
    decoder = json.JSONDecoder()
    buf, pos, eof = '', 0, False
    def refill():
        nonlocal buf, pos, eof
        buf = buf[pos:] + stream.read(1024 * 1024)
        pos = 0
        if len(buf) == 0: eof = True
    refill()
    def whitespace():
        nonlocal pos
        while True:
            while pos < len(buf) and buf[pos].isspace(): pos += 1
            if pos < len(buf) or eof: return
            refill()
    def decode():
        nonlocal pos, buf, eof
        while True:
            try:
                value, pos = decoder.raw_decode(buf, pos)
                return value
            except json.JSONDecodeError:
                remainder = buf[pos:]
                chunk = stream.read(1024 * 1024)
                if not chunk: raise ValueError('Incomplete JSON mapping')
                buf, pos = remainder + chunk, 0
    whitespace()
    if not buf or buf[pos] != '{': raise ValueError('Expected JSON object')
    pos += 1
    while True:
        whitespace()
        if pos < len(buf) and buf[pos] == '}': return
        key = decode()
        whitespace()
        if buf[pos] != ':': raise ValueError('Missing JSON colon')
        pos += 1
        whitespace()
        yield str(key), decode()
        whitespace()
        if buf[pos] == ',': pos += 1
        elif buf[pos] != '}': raise ValueError('Invalid JSON mapping separator')


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.root, self.out = Path(args.data_root).resolve(), Path(args.output).resolve()
        self.local = Path(args.work).resolve()
        self.local.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.local / 'harmonisation.sqlite')
        self.db.executescript('''
          PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS assets (
            loc TEXT PRIMARY KEY, ds TEXT, name TEXT, stem TEXT, size INTEGER,
            stamp TEXT, status TEXT, pixel TEXT, dhash TEXT, width INTEGER, height INTEGER, error TEXT);
          CREATE INDEX IF NOT EXISTS asset_name ON assets(ds,name);
          CREATE INDEX IF NOT EXISTS asset_stem ON assets(ds,stem);
          CREATE TABLE IF NOT EXISTS records (ds TEXT, rkey TEXT, data TEXT,
            PRIMARY KEY(ds,rkey));
          CREATE TABLE IF NOT EXISTS stages (ds TEXT PRIMARY KEY, fingerprint TEXT);
          CREATE TABLE IF NOT EXISTS ocr (ds TEXT, id TEXT, text TEXT, refs TEXT,
            PRIMARY KEY(ds,id));
          CREATE TABLE IF NOT EXISTS content_groups (id TEXT PRIMARY KEY, pixel TEXT,
            context TEXT, data TEXT);
          CREATE TABLE IF NOT EXISTS links (ds TEXT,rkey TEXT,gid TEXT,
            PRIMARY KEY(ds,rkey));
          CREATE INDEX IF NOT EXISTS link_group ON links(gid);
        ''')
        self.manifest = json.loads((self.root/'download_status.json').read_text(encoding='utf-8'))['datasets']
        self.zips = OrderedDict()
        self.start = time.monotonic()

    def archive(self, path):
        absolute = self.root / path
        if path not in self.zips:
            self.zips[path] = zipfile.ZipFile(absolute)
            if len(self.zips) > 4: self.zips.popitem(last=False)[1].close()
        self.zips.move_to_end(path)
        return self.zips[path]

    def read(self, ds, file):
        if '!/' in file:
            archive, member = file.split('!/', 1)
            return self.archive(f'{ds}/{archive}').read(member)
        return (self.root/ds/file).read_bytes()

    def index_assets(self):
        for ds in DATASETS:
            for file in self.manifest[ds]['files']:
                p = self.root/ds/file
                if p.suffix.lower() in SUFFIXES:
                    st = p.stat()
                    self.add_asset(ds, f'{ds}/{file}', p.name, st.st_size, str(st.st_mtime_ns))
                elif p.suffix.lower() == '.zip':
                    stamp = str(p.stat().st_mtime_ns)
                    for info in self.archive(f'{ds}/{file}').infolist():
                        member = info.filename
                        name = PurePosixPath(member).name
                        if (not info.is_dir() and '__MACOSX/' not in member and not name.startswith('._')
                                and PurePosixPath(member).suffix.lower() in SUFFIXES):
                            self.add_asset(ds, {'archive': f'{ds}/{file}', 'member': member},
                                           name, info.file_size, f'{stamp}:{info.CRC}')
            self.db.commit()
            print('Indexed assets:', ds, flush=True)

    def add_asset(self, ds, loc, name, size, stamp):
        key = dumps(loc)
        self.db.execute('''INSERT INTO assets(loc,ds,name,stem,size,stamp) VALUES(?,?,?,?,?,?)
          ON CONFLICT(loc) DO UPDATE SET size=excluded.size,stamp=excluded.stamp,
          status=CASE WHEN assets.stamp=excluded.stamp AND assets.size=excluded.size
                      THEN assets.status ELSE NULL END,
          pixel=CASE WHEN assets.stamp=excluded.stamp AND assets.size=excluded.size THEN assets.pixel ELSE NULL END,
          dhash=CASE WHEN assets.stamp=excluded.stamp AND assets.size=excluded.size THEN assets.dhash ELSE NULL END''',
          (key, ds, name.lower(), PurePosixPath(name).stem.lower(), size, stamp))

    def image(self, ds, name, split=None):
        ds = 'FHM_FHM-FG' if ds == 'HatReD' else ds
        name = PurePosixPath(str(name).replace('\\','/')).name.lower()
        found = self.db.execute('SELECT loc FROM assets WHERE ds=? AND name=? ORDER BY loc', (ds,name)).fetchall()
        if not found:
            found = self.db.execute('SELECT loc FROM assets WHERE ds=? AND stem=? ORDER BY loc',
                                     (ds,PurePosixPath(name).stem)).fetchall()
        if not found: return f'{ds}/MISSING/{name}'
        if len(found)>1 and split:
            if ds=='MAMI':
                directory='test_images/' if split=='test' else 'training_images/'
                preferred=[r for r in found if directory in r[0]]
                if preferred:found=preferred
            preferred = [r for r in found if f'/{split}/' in r[0] and '/subTaskA/' in r[0]]
            if not preferred: preferred = [r for r in found if f'/{split}/' in r[0]]
            if preferred: found = preferred
        return json.loads(found[0][0])

    def base(self, ds, key, image, text=None, context=None):
        return {'id': re.sub('[^a-z0-9]+','_',ds.lower()).strip('_')+'_'+str(key),
            'source_dataset': ds, 'image': image, 'text': clean(text), 'context_text': clean(context),
            'description': None, 'split': 'unassigned', 'dataset_domain': DOMAINS[ds],
            'labels': dict.fromkeys(LABELS), 'phenomena': dict.fromkeys(PHENOMENA),
            'topic': None, 'target': {'entity_type': None,
                'identity_categories': dict.fromkeys(IDENTITIES), 'identity_groups': None},
            'attack_types': None, 'auxiliary_labels': {},
            'annotation': {'definition_version':'project_v1','field_sources':{},
                'mapping_rules': [], 'review_status':'source_mapping_only',
                'conflicts': [], 'unresolved_reasons': []}, 'ref': []}

    def set(self, record, path, value, rule):
        if value is None: return
        node = record
        parts = path.split('.')
        for p in parts[:-1]: node = node[p]
        node[parts[-1]] = value
        record['annotation']['field_sources'][path] = 'source_mapping'
        if rule not in record['annotation']['mapping_rules']:
            record['annotation']['mapping_rules'].append(rule)

    def emit(self, ds, key, image, raw, file, row, split='unassigned', text=None, context=None,
             mapfn=None, source_split=None, note=None, description=None):
        record = self.base(ds,key,image,text,context)
        record['split'] = split
        record['description'] = description
        record['ref'] = [{'source_dataset':ds, 'original_id':str(raw.get('id',raw.get('tweet_id',raw.get('index',key)))),
            'original_split': source_split or split, 'source_file':file, 'row_or_key':row,
            'paper_url':PAPERS[ds], 'original_annotations':raw}]
        if note: record['annotation']['unresolved_reasons'].append(note)
        if mapfn: mapfn(record)
        old = self.db.execute('SELECT data FROM records WHERE ds=? AND rkey=?',(ds,str(key))).fetchone()
        if old: record = merge(json.loads(old[0]),record)
        self.db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?)',(ds,str(key),dumps(record)))

    def csv(self, ds, file, literal=False): return csvrows(self.read(ds,file),literal)
    def jl(self, ds, file): return jsonlines(self.read(ds,file))

    def normalize(self):
        source_code = sha(Path(__file__).read_bytes())
        for ds in DATASETS:
            stats = [(f,(self.root/ds/f).stat().st_size,(self.root/ds/f).stat().st_mtime_ns)
                     for f in self.manifest[ds]['files']]
            fingerprint = sha(dumps([VERSION,source_code,stats]))
            old = self.db.execute('SELECT fingerprint FROM stages WHERE ds=?',(ds,)).fetchone()
            if old and old[0]==fingerprint:
                print('Reusing normalized:',ds,flush=True); continue
            self.db.execute('DELETE FROM records WHERE ds=?',(ds,))
            self.db.execute('DELETE FROM ocr WHERE ds=?',(ds,))
            getattr(self,'load_'+ds.replace('-','_'))()
            self.db.execute('INSERT OR REPLACE INTO stages VALUES(?,?)',(ds,fingerprint))
            self.db.commit()
            print('Normalized:',ds,self.db.execute('SELECT COUNT(*) FROM records WHERE ds=?',(ds,)).fetchone()[0],flush=True)

    def load_FHM_FHM_FG(self):
        ds='FHM_FHM-FG'
        for file in self.manifest[ds]['files']:
            if not file.endswith(('.json','.jsonl')): continue
            for line,r in self.jl(ds,file):
                key=PurePosixPath(r['img']).stem
                def mapping(o):
                    native=r.get('label')
                    if 'gold_hate' in r: native=int(r['gold_hate']==['hateful'])
                    if native is not None: o['auxiliary_labels']['source_hate']=bool(int(native))
                    if native is not None and int(native)==1:
                        self.set(o,'labels.identity_hate',True,'FHM_positive_identity_attack')
                    for pc in r.get('gold_pc',[]):
                        category={'race':'race_ethnicity','religion':'religion','nationality':'nationality',
                                  'sex':'sex','disability':'disability'}.get(pc)
                        if category: self.set(o,'target.identity_categories.'+category,True,'FHM_FG_positive_target')
                    attacks=[{'inciting_violence':'incitement_to_violence','dehumanizing':'dehumanization',
                              'mocking':'insult','slurs':'insult'}.get(a,a)
                             for a in r.get('gold_attack',[]) if a!='attack_empty']
                    if attacks: self.set(o,'attack_types',sorted(set(attacks)),'FHM_FG_attack_types')
                self.emit(ds,key,self.image(ds,r['img']),r,file,line,split_of(file),r.get('text'),mapfn=mapping,
                    source_split=r.get('set_name',PurePosixPath(file).stem),
                    note='Source negatives do not exhaust project_v1 stereotype/objectification scope; sex category retains source granularity.')

    def load_MAMI(self):
        ds='MAMI'
        sources=['archives/MAMI_2022_images.zip!/training_images/training.csv']
        sources += [f for f in self.manifest[ds]['files'] if f.endswith('.tsv')]
        for file in sources:
            for line,r in self.csv(ds,file,'!/training_images/training.csv' in file):
                canonical='train' if split_of(file)=='val' else split_of(file)
                collision=self.db.execute('SELECT COUNT(*) FROM assets WHERE ds=? AND name=?',(ds,r['file_name'].lower())).fetchone()[0]>1
                key=f'{canonical}/{r["file_name"]}' if collision else r['file_name']
                def mapping(o):
                    positive=int(r.get('misogynous',r.get('label')))==1
                    hate_supported=positive and any(int(r[c])==1 for c in ['stereotype','objectification','violence'])
                    o['auxiliary_labels']['source_misogyny']=positive
                    if not positive or hate_supported:
                        self.set(o,'phenomena.misogyny',positive,'MAMI_misogyny_scoped_mapping')
                    if hate_supported:
                        self.set(o,'labels.identity_hate',True,'MAMI_positive_under_expanded_project_v1')
                        self.set(o,'target.identity_categories.sex',True,'MAMI_positive_women_target')
                        self.set(o,'target.identity_groups',['women'],'MAMI_positive_women_target')
                    for col,field in [('stereotype','identity_stereotyping'),('objectification','objectification')]:
                        if int(r[col])==1: self.set(o,'phenomena.'+field,True,'MAMI_positive_subtype')
                    if int(r['violence'])==1:
                        self.set(o,'labels.aggressive',True,'MAMI_call_to_violence')
                tib='annotations_TIB' in file
                native=split_of(file)
                # TIB validation is drawn from official train, not an additional official partition.
                canonical='train' if tib and native=='val' else native
                self.emit(ds,key,self.image(ds,r['file_name'],canonical),r,file,line,canonical,
                    r.get('text',r.get('Text Transcription')),mapfn=mapping,source_split=native,
                    note='MAMI non-misogynous is not global non-hate; TIB validation belongs to official train.')

    def load_PrideMM(self):
        ds='PrideMM'; file='archives/PrideMM.zip!/PrideMM/PrideMM.csv'
        for line,r in self.csv(ds,file):
            def mapping(o):
                o['auxiliary_labels'].update(source_hate=bool(int(r['hate'])),stance=int(r['stance']),humour=bool(int(r['humour'])))
                entity={'0':'undirected','1':'individual','2':'community','3':'organization'}.get(r['target'])
                self.set(o,'target.entity_type',entity,'PrideMM_entity_codebook')
            self.emit(ds,r['name'],self.image(ds,r['name']),r,file,line,r['split'],r['text'],mapfn=mapping,
                      note='Source hate includes institutions/abstract themes; identity hate and per-item topic need review.')

    def load_ToxicTAGS(self):
        ds='ToxicTAGS'
        for file in ['raw/train.csv','raw/test.csv']:
            for line,r in self.csv(ds,file):
                def mapping(o):
                    o['auxiliary_labels']['source_toxic']=r['binary']=='T'
                    if r['finegrained'] in ('H','O'):
                        self.set(o,'labels.toxic',True,'ToxicTAGS_H_O_abusive_content')
                    if r['finegrained']=='N':
                        self.set(o,'labels.toxic',False,'ToxicTAGS_normal_absence_of_toxicity')
                        self.set(o,'labels.offensive',False,'ToxicTAGS_normal_absence_of_offense')
                    if r['finegrained']=='H': self.set(o,'labels.identity_hate',True,'ToxicTAGS_H_identity_attack')
                    if r['finegrained']=='O': self.set(o,'labels.offensive',True,'ToxicTAGS_O_offense')
                    o['auxiliary_labels']['finegrained']=r['finegrained']
                self.emit(ds,r['img'],self.image(ds,r['img']),r,file,line,split_of(file),r['ocr'],r['title'],mapfn=mapping,
                    note='N/O/D do not exhaust expanded project_v1 stereotypes; dangerous is not automatically aggressive.')

    def load_CrisisHateMM(self):
        ds='CrisisHateMM'
        for file in self.manifest[ds]['files']:
            if '/extracted_text/' not in file: continue
            for line,r in self.csv(ds,file):
                key=PurePosixPath(r['filename']).stem
                prev=self.db.execute('SELECT text,refs FROM ocr WHERE ds=? AND id=?',(ds,key)).fetchone()
                refs=json.loads(prev[1]) if prev else []
                refs.append({'source_file':file,'row_or_key':line,'original_annotations':r})
                self.db.execute('INSERT OR REPLACE INTO ocr VALUES(?,?,?,?)',(ds,key,clean(r['text']),dumps(refs)))
        for file in self.manifest[ds]['files']:
            if '/train/subTask' not in '/'+file or Path(file).suffix.lower() not in SUFFIXES: continue
            key=PurePosixPath(file).stem
            task='B' if '/subTaskB/' in file else 'A'
            category=PurePosixPath(file).parent.name
            self.crisis_emit(key,{'folder_label':category,'task':task},file,None,'train',task,category)
        for file in self.manifest[ds]['files']:
            if '/val/' in file and file.endswith('.csv'):
                task='B' if 'subtaskB' in file else 'A'
                for line,r in self.csv(ds,file): self.crisis_emit(str(r['index']),r,file,line,'val',task,int(r['Label']))
            elif file.endswith('.zip') and 'gold' in file:
                task='B' if 'targetsofhate' in file else 'A'
                source=file+'!/submission.json'
                for line,r in self.jl(ds,source): self.crisis_emit(str(r['index']),r,source,line,'test',task,int(r['prediction']))

    def crisis_emit(self,key,r,file,line,split,task,label):
        ds='CrisisHateMM'
        ocr=self.db.execute('SELECT text,refs FROM ocr WHERE ds=? AND id=?',(ds,key)).fetchone()
        def mapping(o):
            if task=='A': o['auxiliary_labels']['source_hate']=label in (1,'Hate Speech')
            else:
                entity={0:'individual',1:'community',2:'organization',
                        'Individual':'individual','Community':'community','Organization':'organization'}.get(label)
                self.set(o,'target.entity_type',entity,'Crisis_entity_codebook')
            if ocr: o['auxiliary_labels']['ocr_references']=json.loads(ocr[1])
        self.emit(ds,key,self.image(ds,key,split),r,file,line,split,ocr[0] if ocr else None,mapfn=mapping,
                  note='Source hate/target tasks are joined by original ID; identity basis needs review.')

    def load_MIMIC(self):
        ds='MIMIC';file='raw/dataset.csv'
        for line,r in self.csv(ds,file):
            def mapping(o):
                o['auxiliary_labels']['islamophobia']=bool(int(r['label']))
                if int(r['label'])==1:
                    self.set(o,'labels.identity_hate',True,'MIMIC_positive_anti_Muslim_hate')
                    self.set(o,'target.identity_categories.religion',True,'MIMIC_positive_religion_target')
                    self.set(o,'target.identity_groups',['Muslims'],'MIMIC_positive_religion_target')
            self.emit(ds,r['image'],self.image(ds,r['image']),r,file,line,mapfn=mapping,
                      note='Negative anti-Muslim annotation does not exclude other hate; OCR absent in release.')

    def load_MMHS150K(self):
        ds='MMHS150K';file='archives/MMHS150K.zip'
        archive=self.archive(f'{ds}/{file}')
        splits={}
        for split in ['train','val','test']:
            for key in archive.read(f'splits/{split}_ids.txt').decode().split():
                if key in splits and splits[key]!=split: splits[key]='conflict'
                else: splits[key]=split
        for name in archive.namelist():
            if name.startswith('img_txt/') and name.endswith('.json'):
                raw=json.loads(archive.read(name))
                self.db.execute('INSERT OR REPLACE INTO ocr VALUES(?,?,?,?)',
                    (ds,PurePosixPath(name).stem,clean(raw.get('img_text')),dumps({'source_file':file+'!/'+name,'original_annotations':raw})))
        self.db.commit()
        with archive.open('MMHS150K_GT.json') as binary:
            with io.TextIOWrapper(binary,encoding='utf-8-sig') as stream:
                for n,(key,r) in enumerate(jsonmap(stream),1):
                    votes=r.get('labels',[])
                    if any(type(x) is not int or x not in range(6) for x in votes): raise ValueError('Invalid MMHS vote')
                    ocr=self.db.execute('SELECT text,refs FROM ocr WHERE ds=? AND id=?',(ds,key)).fetchone()
                    def mapping(o):
                        counts=Counter(votes);n=len(votes)
                        positive=sum(v!=0 for v in votes)
                        native=True if positive>n/2 else False if counts[0]>n/2 else None
                        o['auxiliary_labels'].update(source_hate=native,annotator_count=n,
                            hate_vote_fraction=positive/n if n else None)
                        if sum(counts[c] for c in [1,2,3,4])>n/2:
                            self.set(o,'labels.identity_hate',True,'MMHS_strict_majority_identity_attack_votes')
                        for code,cat,phen in [(1,'race_ethnicity','racism'),(2,'sex',None),
                                               (3,'sexual_orientation','homophobia'),(4,'religion',None)]:
                            if counts[code]>n/2:
                                self.set(o,'target.identity_categories.'+cat,True,'MMHS_strict_majority_specific_category')
                                if phen: self.set(o,'phenomena.'+phen,True,'MMHS_strict_majority_specific_category')
                        if ocr: o['auxiliary_labels']['ocr_reference']=json.loads(ocr[1])
                    self.emit(ds,key,self.image(ds,key),r,file+'!/MMHS150K_GT.json',key,
                        splits.get(key,'unassigned'),ocr[0] if ocr else None,r.get('tweet_text'),mapfn=mapping,
                        note='Votes are independent judgments, not multilabel targets. OtherHate and source negatives need identity-scope review.')
                    if n%10000==0:
                        self.db.commit();print('MMHS annotations:',n,flush=True)

    def load_HatReD(self):
        ds='HatReD'
        for file in self.manifest[ds]['files']:
            if not file.endswith('.jsonl'):continue
            for line,r in self.jl(ds,file):
                key=PurePosixPath(r['img']).stem
                def mapping(o):
                    if 'reasonings' in r:
                        o['auxiliary_labels']['explanations']=r['reasonings']
                        # Free text target normalization requires reviewer judgment.
                        groups=[v for v in (r.get('target') or []) if isinstance(v,str) and v.strip()]
                        if groups:self.set(o,'target.identity_groups',groups,'HatReD_named_targets')
                self.emit(ds,key,self.image(ds,r['img']),r,file,line,'unassigned',mapfn=mapping,
                    source_split=split_of(file),note='Annotation enrichment of FHM; source train/test is not a new corpus split.')

    def load_HarMeme(self):
        ds='HarMeme';archive='archives/HarMeme_selected_original_data.zip'
        for name in self.archive(f'{ds}/{archive}').namelist():
            if not name.endswith('.jsonl'):continue
            file=archive+'!/'+name
            for line,r in self.jl(ds,file):
                def mapping(o):
                    values=r['labels']
                    o['auxiliary_labels']['harm_severity']=next((v for v in values if 'harmful' in v),None)
                    entity=next((v for v in values if v in ['individual','community','organization','society']),None)
                    self.set(o,'target.entity_type',entity,'HarMeme_entity_type')
                self.emit(ds,r['id'],self.image(ds,r['image']),r,file,line,split_of(name),r['text'],mapfn=mapping,
                    note='Source harm severity retained; does not directly establish identity hate or project harm-promotion label.')

    def load_MultiOFF(self):
        ds='MultiOFF'
        for file in self.manifest[ds]['files']:
            if not file.endswith('.csv'): continue
            for line,r in self.csv(ds,file):
                def mapping(o):
                    if r['label'] not in ['offensive','Non-offensiv']:raise ValueError('Unknown MultiOFF label')
                    o['auxiliary_labels']['source_offensive']=r['label']=='offensive'
                    if r['label']=='Non-offensiv':
                        self.set(o,'labels.offensive',False,'MultiOFF_nonoffensive_absence_of_abuse')
                self.emit(ds,r['image_name'],self.image(ds,r['image_name']),r,file,line,split_of(file),r['sentence'],mapfn=mapping,
                    note='Offense alone does not establish hate; source missing images retained and flagged.')

    def load_GuardHarMem(self):
        ds='GuardHarMem'
        for file in self.manifest[ds]['files']:
            if not file.endswith('.csv'):continue
            for line,r in self.csv(ds,file):
                def mapping(o):
                    o['auxiliary_labels'].update(source_harm=bool(int(r['label'])),
                        harm_category={'0':'mockery','1':'harmful_substances','2':'racism','3':'genuine'}[r['Category']])
                    if r['Category']=='2': self.set(o,'phenomena.racism',True,'Guard_release_category_2_racism')
                    # Captions can include refusals or interpretative content; never used as gold OCR.
                split=split_of(file)
                self.emit(ds,r['img'],self.image(ds,r['img']),r,file,line,split,r['text'],mapfn=mapping,
                    description=None,note='Generated captions retained only in original annotations; category codebook is release-specific. Main CSV has no explicit official split.')

    def raw_image(self, locator):
        if isinstance(locator,str):return (self.root/locator).read_bytes()
        return self.archive(locator['archive']).read(locator['member'])

    def hash_images(self):
        self.db.execute('DROP TABLE IF EXISTS needed_assets')
        self.db.execute('CREATE TABLE needed_assets(loc TEXT PRIMARY KEY)')
        for (data,) in self.db.execute('SELECT data FROM records'):
            loc=dumps(json.loads(data)['image'])
            self.db.execute('INSERT OR IGNORE INTO needed_assets VALUES(?)',(loc,))
        self.db.commit()
        total=self.db.execute('SELECT COUNT(*) FROM needed_assets').fetchone()[0]
        print('Referenced image locations:',total,flush=True)
        done=0
        for (loc,) in self.db.execute('SELECT loc FROM needed_assets ORDER BY loc'):
            cached=self.db.execute('SELECT status,pixel FROM assets WHERE loc=?',(loc,)).fetchone()
            if cached and (cached[1] is not None or cached[0] in ('missing','unreadable')):done+=1;continue
            locator=json.loads(loc)
            status,pixel,dhash,width,height,error='valid',None,None,None,None,None
            try:
                raw=self.raw_image(locator)
                with Image.open(io.BytesIO(raw)) as original:
                    image=ImageOps.exif_transpose(original).convert('RGB')
                    image.load();width,height=image.size
                    pixel=sha(f'{width}x{height}:'.encode()+image.tobytes())
                    small=image.convert('L').resize((9,8))
                    pixels=list(small.getdata())
                    bits=[pixels[y*9+x]>pixels[y*9+x+1] for y in range(8) for x in range(8)]
                    dhash=f'{sum(int(v)<<i for i,v in enumerate(bits)):016x}'
            except Exception as e:
                status='missing' if isinstance(e,FileNotFoundError) else 'unreadable'
                error=f'{type(e).__name__}: {e}'[:800]
            if cached:
                self.db.execute('UPDATE assets SET status=?,pixel=?,dhash=?,width=?,height=?,error=? WHERE loc=?',
                                 (status,pixel,dhash,width,height,error,loc))
            else:
                self.db.execute('INSERT INTO assets(loc,status,error) VALUES(?,?,?)',(loc,status,error))
            done+=1
            if done%500==0:
                self.db.commit(); print(f'Image validation/hash {done}/{total}; elapsed {(time.monotonic()-self.start)/60:.1f} min',flush=True)
        self.db.commit()

    def group(self):
        self.db.execute('DELETE FROM content_groups');self.db.execute('DELETE FROM links')
        for ds,key,data in self.db.execute('SELECT ds,rkey,data FROM records ORDER BY ds,rkey'):
            record=json.loads(data)
            asset=self.db.execute('SELECT status,pixel,error FROM assets WHERE loc=?',(dumps(record['image']),)).fetchone()
            status,pixel,error=asset if asset else ('missing',None,'Not indexed')
            # Exact pixels include the embedded text; external context distinguishes publications.
            identity=sha(dumps([pixel,record['context_text']])) if pixel else sha(dumps([ds,key]))
            gid='meme_'+identity[:24]
            record['image_validation']={'status':status,'error':error}
            record['duplicate_group_id']=gid
            record['image_group_id']='image_'+pixel[:24] if pixel else None
            record['canonical_id']=gid
            old=self.db.execute('SELECT data FROM content_groups WHERE id=?',(gid,)).fetchone()
            joined=merge(json.loads(old[0]),record) if old else record
            joined['id']=gid
            self.db.execute('INSERT OR REPLACE INTO content_groups VALUES(?,?,?,?)',
                             (gid,pixel,record['context_text'],dumps(joined)))
            self.db.execute('INSERT INTO links VALUES(?,?,?)',(ds,key,gid))
            self.db.execute('UPDATE records SET data=? WHERE ds=? AND rkey=?',(dumps(record),ds,key))
        self.db.commit()

    def export(self):
        self.out.mkdir(parents=True,exist_ok=True)
        (self.out/'normalized').mkdir(exist_ok=True)
        reports=self.out/'reports';reports.mkdir(exist_ok=True)
        coverage={};issues=[]
        def write_file(path, cursor, name):
            temp=path.with_suffix(path.suffix+'.partial')
            stats={'records':0,'valid_images':0,'unreadable_images':0,'fields':{},'split_counts':{},'conflicted_records':0}
            counts=defaultdict(Counter);splits=Counter()
            with temp.open('w',encoding='utf-8') as stream:
                for (data,) in cursor:
                    record=json.loads(data)
                    stream.write(dumps(record)+'\n')
                    stats['records']+=1;splits[record['split']]+=1
                    valid=record['image_validation']['status']=='valid'
                    stats['valid_images' if valid else 'unreadable_images']+=1
                    if record['annotation']['conflicts']:stats['conflicted_records']+=1
                    for section,keys in [('labels',LABELS),('phenomena',PHENOMENA)]:
                        for key in keys:
                            value=record[section].get(key)
                            counts[section+'.'+key]['unknown' if value is None else str(value).lower()]+=1
                    counts['topic']['unknown' if record['topic'] is None else 'known']+=1
                    if not valid and name=='master':issues.append({'id':record['id'],'image':record['image'],**record['image_validation']})
            temp.replace(path)
            stats['fields']={k:dict(v) for k,v in counts.items()};stats['split_counts']=dict(splits)
            coverage[name]=stats
        for ds in DATASETS:
            write_file(self.out/'normalized'/f'{ds}.jsonl',
                       self.db.execute('SELECT data FROM records WHERE ds=? ORDER BY rkey',(ds,)),ds)
            print('Exported',ds,coverage[ds]['records'],flush=True)
        write_file(self.out/'master_corpus.jsonl',self.db.execute('SELECT data FROM content_groups ORDER BY id'),'master')
        with (self.out/'hate_training_candidates.jsonl').open('w',encoding='utf-8') as f:
            for (data,) in self.db.execute('SELECT data FROM content_groups'):
                r=json.loads(data)
                if r['labels']['identity_hate'] is not None and r['image_validation']['status']=='valid' and r['split']=='train':
                    f.write(data+'\n')
        with (reports/'duplicate_links.jsonl').open('w',encoding='utf-8') as f:
            for ds,key,gid in self.db.execute('SELECT ds,rkey,gid FROM links'):
                f.write(dumps({'source_dataset':ds,'source_key':key,'canonical_id':gid})+'\n')
        with (reports/'image_groups.jsonl').open('w',encoding='utf-8') as f:
            # Image grouping includes distinct external-context records, for split leakage checks.
            for pixel,count in self.db.execute('SELECT pixel,COUNT(*) FROM content_groups WHERE pixel IS NOT NULL GROUP BY pixel HAVING COUNT(*)>1'):
                ids=[x[0] for x in self.db.execute('SELECT id FROM content_groups WHERE pixel=?',(pixel,))]
                f.write(dumps({'image_group_id':'image_'+pixel[:24],'canonical_ids':ids})+'\n')
        with (reports/'near_duplicate_candidates.jsonl').open('w',encoding='utf-8') as f:
            for dhash,count in self.db.execute('SELECT dhash,COUNT(DISTINCT pixel) FROM assets WHERE status="valid" GROUP BY dhash HAVING COUNT(DISTINCT pixel)>1'):
                locs=[json.loads(x[0]) for x in self.db.execute('SELECT loc FROM assets WHERE dhash=?',(dhash,))]
                f.write(dumps({'dhash':dhash,'locations':locs,'status':'candidate_only_not_merged'})+'\n')
        record_count=sum(coverage[ds]['records'] for ds in DATASETS)
        result={'version':VERSION,'definition_version':'project_v1','created_at':datetime.now(timezone.utc).isoformat(),
            'source_records_after_intrasource_join':record_count,
            'unique_content_context_records':coverage['master']['records'],
            'exact_duplicate_annotation_records_joined':record_count-coverage['master']['records'],
            'coverage':coverage,'image_issues':issues,
            'limitations':['No independent human review; mappings are source-derived.',
              'Near-duplicate dHash collisions are candidates only; general near-duplicate/augmentation review incomplete.',
              'No global non-hate inferred from narrow or original negatives under the expanded project stereotype rule.',
              'No AI labels or classifier predictions are presented as gold.',
              'Conflicting splits are marked conflict, not reassigned to train.'],
            'wall_seconds':round(time.monotonic()-self.start,1)}
        (reports/'coverage.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        lines=['# Harmonisation results',f'Normalized source records: {record_count:,}',
               f'Consolidated content/context records: {coverage["master"]["records"]:,}',
               '','| Source | Records | Valid images | Hate positive | Hate negative | Hate unknown |',
               '|---|---:|---:|---:|---:|---:|']
        for ds in DATASETS+['master']:
            s=coverage[ds];c=s['fields']['labels.identity_hate']
            lines.append(f'| {ds} | {s["records"]:,} | {s["valid_images"]:,} | {c.get("true",0):,} | {c.get("false",0):,} | {c.get("unknown",0):,} |')
        lines+=['','Source negatives are not automatically global non-hate under project_v1.',
                 'Review/prediction stages must preserve nulls and source provenance.',
                 'See coverage.json for every label and phenomenon, split conflicts and image issues.']
        (reports/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        guide=self.out/'project_v1.txt';temporary=guide.with_name(guide.name+'.'+uuid4().hex+'.tmp')
        temporary.write_text(Path(__file__).with_name('project_v1.txt').read_text(encoding='utf-8'),encoding='utf-8')
        temporary.replace(guide)
        print('EXPORT COMPLETE',dumps({'source_records':record_count,'master':coverage['master']['records']}),flush=True)


def merge(left,right):
    """Union evidence without voting duplicated annotations or hiding conflicts."""
    import copy
    out=copy.deepcopy(left)
    ann=out['annotation']
    conflicts=ann['conflicts']
    def conflict(path,a,b):
        item={'field':path,'values':[a,b]}
        if item not in conflicts:conflicts.append(item)
    def scalar(path,a,b):
        if a is None:return b
        if b is None or a==b:return a
        conflict(path,a,b);return None
    out['ref'] += [r for r in right['ref'] if r not in out['ref']]
    if right['source_dataset']!=out['source_dataset']:
        out['source_dataset']='multiple'
    # Persist a conflict even after an intervening third annotation.
    for section in ['labels','phenomena']:
        for key in out[section]:
            path=section+'.'+key
            out[section][key]=scalar(path,out[section][key],right[section][key])
            if any(c['field']==path for c in conflicts):out[section][key]=None
    for key in IDENTITIES:
        path='target.identity_categories.'+key
        out['target']['identity_categories'][key]=scalar(path,out['target']['identity_categories'][key],right['target']['identity_categories'][key])
        if any(c['field']==path for c in conflicts):out['target']['identity_categories'][key]=None
    out['target']['entity_type']=scalar('target.entity_type',out['target']['entity_type'],right['target']['entity_type'])
    for key in ['identity_groups']:
        a,b=out['target'][key],right['target'][key]
        out['target'][key]=sorted(set((a or [])+(b or []))) if a is not None or b is not None else None
    for key in ['attack_types']:
        a,b=out[key],right[key]
        out[key]=sorted(set((a or [])+(b or []))) if a is not None or b is not None else None
    for key in ['text','context_text','description']:
        if out[key] is None:out[key]=right[key]
        elif right[key] is not None and out[key]!=right[key]:conflict(key,out[key],right[key])
    if out['split']=='unassigned':out['split']=right['split']
    elif right['split']!='unassigned' and out['split']!=right['split']:
        conflict('split',out['split'],right['split']);out['split']='conflict'
    if right['dataset_domain']!=out['dataset_domain']:out['dataset_domain']='mixed'
    for k,v in right['auxiliary_labels'].items():
        if k not in out['auxiliary_labels']:out['auxiliary_labels'][k]=v
        elif out['auxiliary_labels'][k]!=v:conflict('auxiliary_labels.'+k,out['auxiliary_labels'][k],v)
    ann['mapping_rules']=sorted(set(ann['mapping_rules']+right['annotation']['mapping_rules']))
    ann['unresolved_reasons']=sorted(set(ann['unresolved_reasons']+right['annotation']['unresolved_reasons']))
    ann['field_sources'].update(right['annotation']['field_sources'])
    if right['annotation'].get('ai_reviews'):
        reviews=ann.setdefault('ai_reviews',[])
        reviews.extend(x for x in right['annotation']['ai_reviews'] if x not in reviews)
    for c in right['annotation']['conflicts']:
        if c not in conflicts:conflicts.append(c)
    for section in ['labels','phenomena']:
        for key in out[section]:
            if any(c['field']==section+'.'+key for c in conflicts):out[section][key]=None
    for conflict in conflicts:
        path=conflict['field']
        if path=='target.entity_type':out['target']['entity_type']=None
        if path.startswith(('labels.','phenomena.','target.identity_categories.')) or path=='target.entity_type':
            ann['field_sources'].pop(path,None)
    if conflicts:ann['review_status']='conflict_needs_review'
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',default=str(DATA_ROOT))
    parser.add_argument('--output',default=str(DATA_ROOT / 'MEME DATASET HARMONISED'))
    parser.add_argument('--work',default=str(Path(__file__).parent/'cache'))
    parser.add_argument('--normalize-only',action='store_true',help='Stage adapters without repeating the historical full image audit')
    args=parser.parse_args()
    p=Pipeline(args)
    try:
        p.index_assets();p.normalize()
        if not args.normalize_only:p.hash_images();p.group();p.export()
    finally:
        p.db.commit();p.db.close()
        for z in p.zips.values():z.close()


if __name__=='__main__':main()
