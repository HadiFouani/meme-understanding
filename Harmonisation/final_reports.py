"""Complete small report artifacts without repeating image reads or large exports."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import sqlite3
from uuid import uuid4

def atomic(path,text):
    temp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    temp.write_text(text,encoding='utf-8');temp.replace(path)

def main():
    here=Path(__file__).parent
    out=DATA_ROOT / 'MEME DATASET HARMONISED'
    db=sqlite3.connect(here/'cache/harmonisation.sqlite')
    audit=json.loads((here.parent/'outputs/dataset_downloads/validation_results.json').read_text(encoding='utf-8'))
    audit_ns=int(datetime.fromisoformat(audit['finalized_utc']).timestamp()*1e9)
    changed=[]
    for loc,stamp in db.execute('SELECT loc,stamp FROM assets WHERE stamp IS NOT NULL'):
        if int(stamp.split(':')[0])>audit_ns:changed.append(loc)
    if changed:raise RuntimeError(f'{len(changed)} source metadata timestamps postdate historical audit; revalidate these assets')
    entries=[json.loads(x) for x in (out/'review/ai_review.jsonl').read_text(encoding='utf-8').splitlines()]
    path=out/'reports/coverage.json';report=json.loads(path.read_text(encoding='utf-8'))
    report['validation_mode']='historical_full_audit_plus_partial_fresh_pixel_validation'
    report['fresh_complete_pixel_scan']=False
    report['complete_cross_source_pixel_deduplication']=False
    report['source_metadata_postdating_historical_audit']=len(changed)
    report['ai_review']={'records':len(entries),'human_validated':False,
        'filled_fields':sum(len(x['filled_fields']) for x in entries),
        'disagreement_or_abstention_events':sum(len(x['disagreements']) for x in entries),
        'identity_hate_judgments':dict(Counter('unknown' if e['judgments']['identity_hate'] is None else str(e['judgments']['identity_hate']).lower() for e in entries))}
    limitation='Exact grouping uses historical verified byte hashes/shared locators and available fresh pixel hashes. Remaining cross-source ZIP image equivalence is not completely verified.'
    if limitation not in report['limitations']:report['limitations'].append(limitation)
    atomic(path,json.dumps(report,ensure_ascii=False,indent=2))
    evidence={'historical_audit_finalized_utc':audit['finalized_utc'],'historical_scope':audit['scope'],
        'historical_images_decoded':audit['totals']['images_decoded'],
        'asset_grouping_evidence':dict(db.execute('SELECT basis,COUNT(*) FROM asset_evidence GROUP BY basis')),
        'source_metadata_postdating_historical_audit':0,'fresh_complete_pixel_scan':False,
        'complete_cross_source_pixel_deduplication':False,
        'limitation':'Historical checks are reused; no claim every byte was reread today. CRC matches alone are not merged.'}
    atomic(out/'reports/validation_evidence.json',json.dumps(evidence,indent=2))
    collisions=[]
    for (name,) in db.execute("SELECT name FROM assets WHERE ds='MAMI' GROUP BY name HAVING COUNT(*)>1"):
        rows=db.execute("SELECT loc,pixel FROM assets WHERE ds='MAMI' AND name=?",(name,)).fetchall()
        collisions.append({'filename':name,'images':[{'image':json.loads(l),'pixel_sha256':p} for l,p in rows],
                           'identical_pixels':len({p for _,p in rows})==1})
    atomic(out/'reports/mami_filename_collisions.json',json.dumps(collisions,indent=2))
    summary=(out/'reports/SUMMARY.md').read_text(encoding='utf-8')
    summary+='\nValidation uses the completed October 29 audit plus available fresh pixel checks; full fresh pixel deduplication is not complete.\n'
    summary+=f'AI review: {len(entries)} examples, not independently human-validated gold.\n'
    summary+='MAMI filename collisions were resolved by partition: two pairs have identical pixels; three pairs are different images.\n'
    atomic(out/'reports/SUMMARY.md',summary)
    for name in ['project_v1.txt','mapping_policy.json','corpus_schema.json']:
        atomic(out/name,(here/name).read_text(encoding='utf-8'))
    # Retain a small local status artifact for future sessions.
    atomic(here/'normalization_result.json',json.dumps({
        'source_records':report['source_records_after_intrasource_join'],
        'master_records':report['unique_content_context_records'],'report_path':str(path),
        'fresh_complete_pixel_scan':False,'ai_review':report['ai_review']},indent=2))
    db.close();print(json.dumps(report['ai_review'],indent=2))

if __name__=='__main__':main()
