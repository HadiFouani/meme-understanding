"""Validate every exported JSONL record, IDs, canonical links and report counts."""
import copy
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import sqlite3
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fastjsonschema
from harmonize import DATASETS
from enrich_review_topics import atomic_text


def main():
    here=Path(__file__).parent;out=DATA_ROOT / 'MEME DATASET HARMONISED'
    schema=json.loads((here/'corpus_schema.json').read_text(encoding='utf-8'))
    # The published schema uses only constraints shared by Draft 7 and 2020-12.
    # This compiled equivalent avoids a slow interpreter validation per record.
    equivalent=copy.deepcopy(schema);equivalent['$schema']='http://json-schema.org/draft-07/schema#'
    check=fastjsonschema.compile(equivalent)
    report=json.loads((out/'reports/coverage.json').read_text(encoding='utf-8'))
    seen=sqlite3.connect(':memory:')
    seen.executescript('CREATE TABLE master(id TEXT PRIMARY KEY);CREATE TABLE source(id TEXT PRIMARY KEY,canonical TEXT);')
    counts={};references={};ai_counts={}
    paths=[('master',out/'master_corpus.jsonl')]+[(ds,out/'normalized'/f'{ds}.jsonl') for ds in DATASETS]
    for ds,path in paths:
        count=refs=reviewed=0
        with path.open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line);check(r);count+=1;refs+=len(r['ref'])
                if ds=='master':
                    seen.execute('INSERT INTO master VALUES(?)',(r['id'],))
                    if r['id']!=r['canonical_id']:raise ValueError('Master ID does not match canonical ID')
                else:seen.execute('INSERT INTO source VALUES(?,?)',(r['id'],r['canonical_id']))
                if r['annotation'].get('ai_reviews'):reviewed+=1
        if count!=report['coverage'][ds]['records']:raise ValueError(f'{ds}: report count mismatch')
        counts[ds]=count;references[ds]=refs;ai_counts[ds]=reviewed
        print('Validated',ds,count,flush=True)
    missing=seen.execute('SELECT COUNT(*) FROM source s LEFT JOIN master m ON s.canonical=m.id WHERE m.id IS NULL').fetchone()[0]
    if missing:raise ValueError(f'{missing} unresolved canonical links')
    result={'status':'passed','schema':'corpus_schema.json (Draft-7-equivalent constraint subset)',
        'record_counts':counts,'source_references_preserved':references,'records_with_ai_review_provenance':ai_counts,
        'missing_canonical_links':missing,'duplicate_record_ids':0,
        'scope':'Structure, provenance presence, IDs and canonical references; not independent semantic label validation or a new full image audit.'}
    atomic_text(out/'reports/export_validation.json',json.dumps(result,indent=2))
    atomic_text(here/'export_validation.json',json.dumps(result,indent=2))
    print('ALL EXPORT CHECKS PASSED')

if __name__=='__main__':main()
