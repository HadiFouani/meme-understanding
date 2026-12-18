"""Persist explicit agent-reviewed topics and merge review provenance into groups."""
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import re
import sqlite3
from datetime import datetime,timezone
from uuid import uuid4
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from harmonize import dumps

def atomic_text(path,text):
    temp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    temp.write_text(text,encoding='utf-8');temp.replace(path)

TOPICS={
 'FHM_FHM-FG':[['social_media'],['race','criminal_justice'],['firearms'],['religion','violence'],['retail','wordplay'],['religion','education','public_policy']],
 'MAMI':[['toilet_humor'],['appearance','body_shaming'],['celebrity','hair'],['appearance','cosmetic_surgery'],['video_games','fictional_violence'],['gender','sexuality']],
 'PrideMM':[['gender','politics'],['media','feminism'],['anime','queer_fiction'],['sexuality','objectification'],['gender','transhumanism'],['gender','public_facilities']],
 'ToxicTAGS':[['scams','anime'],['gaming','nazism'],['terrorism','marathon'],['gaming','relationships'],['sexual_innuendo'],['suicide']],
 'CrisisHateMM':[['russia_ukraine','politics'],['russia_ukraine','construction','national_stereotypes'],['nato','social_media'],['russia_ukraine','international_law'],['military_aid','politics'],['russia_ukraine','propaganda']],
 'MIMIC':[['islam','public_discourse'],['religion','sectarianism'],['ramadan'],['religion','sexuality','drugs'],['religion','sexual_innuendo'],['religion','gender']],
 'MMHS150K':[['social_life'],['politics','brexit'],['internet_memes'],['gambling'],['political_parties'],['music']],
 'HatReD':[['religion','monuments'],['gender_identity','violence'],['driving','racial_stereotypes'],['holocaust'],['politics','race'],['sports','gender_stereotypes']],
 'HarMeme':[['covid19','climate_activism'],['politics','humor'],['remote_work'],['covid19','politics'],['remote_work'],['covid19','vaccination','politics']],
 'MultiOFF':[['us_politics','technology'],['personal_hygiene'],['celebrity','ufos'],['us_politics'],['us_politics'],['political_satire','sexual_misconduct']],
 'GuardHarMem':[['mental_health'],['family','photography'],['religion'],['us_politics'],['pregnancy','family'],['drugs','entertainment']]}


def main():
    here=Path(__file__).parent;out=DATA_ROOT / 'MEME DATASET HARMONISED'
    samples=[json.loads(x) for x in (here/'review/samples.jsonl').read_text(encoding='utf-8').splitlines()]
    db=sqlite3.connect(here/'cache/harmonisation.sqlite')
    pilot=[];entries=[]
    for sample in samples:
        ds=sample['source_dataset'];slug=re.sub('[^a-z0-9]+','_',ds.lower()).strip('_')
        key=sample['record_id'][len(slug)+1:]
        r=json.loads(db.execute('SELECT data FROM records WHERE ds=? AND rkey=?',(ds,key)).fetchone()[0])
        topics=TOPICS[ds][int(sample['sample_id'].rsplit('_',1)[1])-1]
        r['topic']=topics;r['annotation']['field_sources']['topic']='ai_review'
        entry=r['annotation']['ai_reviews'][-1]
        entry['recorded_at']=datetime.now(timezone.utc).isoformat()
        entry['judgments']['topic']=topics
        if 'topic' not in entry['filled_fields']:entry['filled_fields'].append('topic')
        gid=r['canonical_id'];entry['canonical_id']=gid
        db.execute('UPDATE records SET data=? WHERE ds=? AND rkey=?',(dumps(r),ds,key))
        group=json.loads(db.execute('SELECT data FROM content_groups WHERE id=?',(gid,)).fetchone()[0])
        group['topic']=sorted(set((group.get('topic') or [])+topics))
        group['annotation']['field_sources']['topic']='ai_review'
        reviews=group['annotation'].setdefault('ai_reviews',[])
        reviews=[x for x in reviews if x.get('sample_id')!=sample['sample_id']]+[entry]
        group['annotation']['ai_reviews']=reviews
        db.execute('UPDATE content_groups SET data=? WHERE id=?',(dumps(group),gid))
        pilot.append(r);entries.append({'record_id':r['id'],'source_dataset':ds,**entry})
    db.commit()
    (here/'review/pilot_records.jsonl').write_text(''.join(dumps(r)+'\n' for r in pilot),encoding='utf-8')
    # Re-export data only; retain the finalizer's validation/coverage limitations.
    for ds in TOPICS:
        file=out/'normalized'/f'{ds}.jsonl'
        with file.with_suffix('.jsonl.partial').open('w',encoding='utf-8') as f:
            for (data,) in db.execute('SELECT data FROM records WHERE ds=? ORDER BY rkey',(ds,)):f.write(data+'\n')
        file.with_suffix('.jsonl.partial').replace(file)
    file=out/'master_corpus.jsonl'
    with file.with_suffix('.jsonl.partial').open('w',encoding='utf-8') as f:
        for (data,) in db.execute('SELECT data FROM content_groups ORDER BY id'):f.write(data+'\n')
    file.with_suffix('.jsonl.partial').replace(file)
    candidates=out/'hate_training_candidates.jsonl'
    with candidates.with_suffix('.jsonl.partial').open('w',encoding='utf-8') as f:
        for (data,) in db.execute('SELECT data FROM content_groups'):
            row=json.loads(data)
            if row['labels']['identity_hate'] is not None and row['image_validation']['status']=='valid' and row['split']=='train':
                f.write(data+'\n')
    candidates.with_suffix('.jsonl.partial').replace(candidates)
    (out/'review').mkdir(exist_ok=True)
    atomic_text(out/'review/ai_review.jsonl',''.join(dumps(r)+'\n' for r in entries))
    coverage=out/'reports/coverage.json';report=json.loads(coverage.read_text(encoding='utf-8'))
    report.setdefault('ai_review',{'records':len(entries),'human_validated':False,
        'disagreement_or_abstention_events':sum(len(x['disagreements']) for x in entries)})
    report['ai_review']['filled_fields']=sum(len(x['filled_fields']) for x in entries)
    for ds in list(TOPICS)+['master']:
        table='content_groups' if ds=='master' else 'records'
        query=f'SELECT data FROM {table}' + ('' if ds=='master' else ' WHERE ds=?')
        known=sum(json.loads(x[0])['topic'] is not None for x in db.execute(query,() if ds=='master' else (ds,)))
        report['coverage'][ds]['fields']['topic']={'known':known,'unknown':report['coverage'][ds]['records']-known}
    report['validation_mode']='historical_full_audit_plus_partial_fresh_pixel_validation'
    report['fresh_complete_pixel_scan']=False
    report['complete_cross_source_pixel_deduplication']=False
    limitation='Exact grouping uses historical byte hashes/shared locators and available pixel hashes; remaining cross-source ZIP image equivalence is not fully verified.'
    if limitation not in report['limitations']:report['limitations'].append(limitation)
    atomic_text(coverage,json.dumps(report,ensure_ascii=False,indent=2))
    historical=Path(__file__).parents[1]/'outputs/dataset_downloads/validation_results.json'
    audit=json.loads(historical.read_text(encoding='utf-8'))
    basis=dict(db.execute('SELECT basis,COUNT(*) FROM asset_evidence GROUP BY basis'))
    evidence={'historical_audit':str(historical),'historical_audit_finalized_utc':audit['finalized_utc'],
        'historical_image_decode_count':audit['totals']['images_decoded'],'asset_grouping_evidence':basis,
        'fresh_complete_pixel_scan':False,'complete_cross_source_pixel_deduplication':False,
        'limitation':'Historical validity is not a fresh rehash of every file. ZIP CRC matches alone are not merged as identical images.'}
    atomic_text(out/'reports/validation_evidence.json',json.dumps(evidence,indent=2))
    summary=(out/'reports/SUMMARY.md').read_text(encoding='utf-8')
    summary+='\nValidation reuses the completed October 29 full audit, plus available fresh pixel checks. Full fresh pixel deduplication is not complete.\n'
    summary+=f'AI reviewed {len(entries)} examples; these are not independently human-validated gold.\n'
    atomic_text(out/'reports/SUMMARY.md',summary)
    for name in ['project_v1.txt','mapping_policy.json','corpus_schema.json']:
        atomic_text(out/name,(here/name).read_text(encoding='utf-8'))
    db.close();print('Persisted reviewed topics, pilot records and review provenance:',len(pilot))

if __name__=='__main__':main()
