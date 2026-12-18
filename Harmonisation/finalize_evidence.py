"""Export using the completed historical audit, saved hashes and current pixel checks.

Historical evidence is explicitly distinguished from a fresh full image scan.
Unverified CRC candidates are never merged as exact duplicates.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import sqlite3
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from harmonize import Pipeline,DATASETS,dumps,sha,merge
from annotate_local import LABELS,PHENOMENA,missing


def refine(r):
    ds=r['source_dataset'];ann=r['annotation']
    def put(path,value,rule=None):
        node=r;parts=path.split('.')
        for x in parts[:-1]:node=node[x]
        node[parts[-1]]=value
        if value is None:ann['field_sources'].pop(path,None)
        else:ann['field_sources'][path]='source_mapping'
        if rule and rule not in ann['mapping_rules']:ann['mapping_rules'].append(rule)
    if ds=='MAMI':
        originals=[ref['original_annotations'] for ref in r['ref']]
        positives=[a for a in originals if int(a.get('misogynous',a.get('label',0)))==1]
        if positives:
            r['auxiliary_labels']['source_misogyny']=True
            if not any(any(int(a.get(c,0))==1 for c in ['stereotype','objectification','violence']) for a in positives):
                for field in ['labels.identity_hate','phenomena.misogyny','target.identity_categories.sex','target.identity_groups']:
                    put(field,None)
                ann['unresolved_reasons'].append('Shaming alone requires identity-basis review under project_v1.')
                ann['mapping_rules']=[x for x in ann['mapping_rules'] if x not in
                    ['MAMI_positive_under_expanded_project_v1','MAMI_positive_women_target','MAMI_misogyny_native']]
    if ds=='MultiOFF':
        source=r['ref'][0]['original_annotations']['label']
        r['auxiliary_labels']['source_offensive']=source=='offensive'
        put('labels.offensive',False if source=='Non-offensiv' else None,
            'MultiOFF_nonoffensive_absence_of_abuse' if source=='Non-offensiv' else None)
        ann['mapping_rules']=[x for x in ann['mapping_rules'] if x!='MultiOFF_offense_native']
        ann['unresolved_reasons'].append('Source offense includes gross/obscene humor beyond the project abusive-offense boundary; positives require review.')
    if ds=='ToxicTAGS':
        code=r['ref'][0]['original_annotations']['finegrained']
        r['auxiliary_labels']['source_toxic']=r['ref'][0]['original_annotations']['binary']=='T'
        put('labels.toxic',False if code=='N' else True if code in ['H','O'] else None,
            'ToxicTAGS_normal_absence_of_toxicity' if code=='N' else 'ToxicTAGS_H_O_abusive_content' if code in ['H','O'] else None)
        if code=='N':put('labels.offensive',False,'ToxicTAGS_normal_absence_of_offense')
        ann['mapping_rules']=[x for x in ann['mapping_rules'] if x!='ToxicTAGS_toxicity_native']
    # Conflicted scalar fields must remain unknown after subsequent annotation joins.
    for conflict in ann['conflicts']:
        path=conflict['field']
        if path.startswith(('labels.','phenomena.','target.identity_categories.')) or path=='target.entity_type':put(path,None)
    return r


def apply_review(r,sample,judgment):
    ann=r['annotation'];filled=[];disagreements=[]
    for field in LABELS+PHENOMENA:
        if field not in judgment:continue
        section='labels' if field in LABELS else 'phenomena'
        old,new=r[section][field],judgment[field]
        path=section+'.'+field
        if old is None and new is not None:
            r[section][field]=new;ann['field_sources'][path]='ai_review';filled.append(path)
        elif old is not None and old!=new:
            r[section][field]=None;ann['field_sources'].pop(path,None)
            conflict={'field':path,'values':[old,new],'reason':'AI review disagreement/abstention; source preserved in ref'}
            ann['conflicts'].append(conflict);disagreements.append(conflict)
    for category in judgment.get('identity_categories',[]):
        if r['target']['identity_categories'][category] is None:
            r['target']['identity_categories'][category]=True
            ann['field_sources']['target.identity_categories.'+category]='ai_review'
            filled.append('target.identity_categories.'+category)
    entry={'origin':'ai_review','reviewer':'Codex conversation agent',
        'definition_version':'project_v1','independent_human_validation':False,
        'sample_id':sample['sample_id'],'method':'visual image and supplied text/context inspection; source labels hidden on review sheets',
        'note':judgment['note'],'review_needed':judgment.get('review_needed',False),
        'filled_fields':filled,'disagreements':disagreements,'judgments':judgment}
    ann.setdefault('ai_reviews',[]).append(entry)
    ann['review_status']='ai_review_needs_adjudication' if entry['review_needed'] or disagreements else 'ai_reviewed_provisional'
    return entry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',default=str(DATA_ROOT))
    parser.add_argument('--output',default=str(DATA_ROOT / 'MEME DATASET HARMONISED'))
    parser.add_argument('--work',default=str(Path(__file__).parent/'cache'))
    args=parser.parse_args();p=Pipeline(args)
    report_path=Path(__file__).parents[1]/'outputs/dataset_downloads/validation_results.json'
    audit=json.loads(report_path.read_text(encoding='utf-8'))
    if not audit.get('finalized_utc') or not audit.get('all_integrity_checks_passed'):
        raise ValueError('A completed successful prior integrity audit is required')
    audit_ns=int(datetime.fromisoformat(audit['finalized_utc']).timestamp()*1e9)
    for loc,stamp,pixel,status in p.db.execute('SELECT loc,stamp,pixel,status FROM assets WHERE stamp IS NOT NULL'):
        if int(stamp.split(':')[0])>audit_ns and not (pixel and status=='valid'):
            raise ValueError('Source changed since historical audit and lacks fresh pixel validation: '+loc)
    bad={}
    for ds,data in audit['datasets'].items():
        for error in data['image_errors']:
            file=error['path']
            if '!/' in file:
                archive,member=file.split('!/',1);loc={'archive':ds+'/'+archive,'member':member}
            else:loc=ds+'/'+file
            bad[dumps(loc)]=error['error']
    p.db.executescript('''CREATE TABLE IF NOT EXISTS asset_evidence
      (loc TEXT PRIMARY KEY,fingerprint TEXT,basis TEXT,validation_origin TEXT);
      CREATE INDEX IF NOT EXISTS content_pixel ON content_groups(pixel);''')
    manifests={}
    for ds in DATASETS:
        manifests[ds]=json.loads((p.root/ds/'acquisition_manifest.json').read_text(encoding='utf-8'))['files']
    verified_bytes={}
    evidence_counts=Counter()
    # Acquisition SHA values were checked in the historical audit; current source
    # size/index metadata are compared, but no claim of freshly recomputed SHA is made.
    for loc,ds,size,pixel in p.db.execute('SELECT loc,ds,size,pixel FROM assets WHERE pixel IS NOT NULL'):
        item=json.loads(loc)
        if isinstance(item,str) and ds:
            meta=manifests[ds].get(item[len(ds)+1:],{})
            if meta.get('sha256') and meta.get('size')==size:verified_bytes[meta['sha256']]=pixel
    for loc,ds,size,status,pixel in p.db.execute('SELECT loc,ds,size,status,pixel FROM assets'):
        item=json.loads(loc)
        fingerprint,basis=None,'shared_image_locator_only'
        origin='fresh_decode' if status=='valid' and pixel else 'historical_audit_'+audit['finalized_utc']
        if pixel:
            fingerprint=pixel;basis='fresh_decoded_pixels'
        elif isinstance(item,str) and ds:
            meta=manifests[ds].get(item[len(ds)+1:],{})
            if meta.get('sha256') and meta.get('size')==size:
                fingerprint=verified_bytes.get(meta['sha256']) or sha('historical_byte_sha256:'+meta['sha256'])
                basis='historically_verified_byte_sha256_size_match'
        if not fingerprint:fingerprint=sha('image_locator:'+loc)
        if loc in bad:
            p.db.execute('UPDATE assets SET status=?,error=? WHERE loc=?',('unreadable',bad[loc],loc))
        elif status is None:
            p.db.execute('UPDATE assets SET status=?,error=NULL WHERE loc=?',('valid',loc))
        p.db.execute('INSERT OR REPLACE INTO asset_evidence VALUES(?,?,?,?)',(loc,fingerprint,basis,origin))
        evidence_counts[basis]+=1
    p.db.commit();print('Reused validation evidence:',dict(evidence_counts),flush=True)
    samples={r['record_id']:r for r in (json.loads(x) for x in (Path(__file__).parent/'review/samples.jsonl').read_text(encoding='utf-8').splitlines())}
    judgments=json.loads((Path(__file__).parent/'review/agent_judgments.json').read_text(encoding='utf-8'))['judgments']
    if set(judgments)!={s['sample_id'] for s in samples.values()}:raise ValueError('Incomplete review judgments')
    review_entries=[]
    p.db.execute('DELETE FROM content_groups');p.db.execute('DELETE FROM links')
    for n,(ds,key,data) in enumerate(p.db.execute('SELECT ds,rkey,data FROM records ORDER BY ds,rkey'),1):
        r=refine(json.loads(data))
        if r['id'] in samples:
            sample=samples[r['id']];entry=apply_review(r,sample,judgments[sample['sample_id']])
            review_entries.append({'record_id':r['id'],'source_dataset':ds,**entry})
        loc=dumps(r['image'])
        asset=p.db.execute('SELECT status,error FROM assets WHERE loc=?',(loc,)).fetchone()
        evidence=p.db.execute('SELECT fingerprint,basis,validation_origin FROM asset_evidence WHERE loc=?',(loc,)).fetchone()
        if evidence:fingerprint,basis,origin=evidence
        else:fingerprint,basis,origin=sha(loc),'unavailable_locator','missing_reference'
        status,error=asset if asset else ('missing','Image reference absent from indexed release')
        r['image_validation']={'status':status,'error':error,'evidence':origin,'full_fresh_scan':False}
        gid='meme_'+sha(dumps([fingerprint,r['context_text']]))[:24]
        r['duplicate_group_id']=r['canonical_id']=gid
        r['image_group_id']='image_'+fingerprint[:24] if status=='valid' else None
        r['deduplication_evidence']=basis
        p.db.execute('UPDATE records SET data=? WHERE ds=? AND rkey=?',(dumps(r),ds,key))
        old=p.db.execute('SELECT data FROM content_groups WHERE id=?',(gid,)).fetchone()
        joined=merge(json.loads(old[0]),r) if old else r
        joined['id']=gid
        p.db.execute('INSERT OR REPLACE INTO content_groups VALUES(?,?,?,?)',(gid,fingerprint,r['context_text'],dumps(joined)))
        p.db.execute('INSERT INTO links VALUES(?,?,?)',(ds,key,gid))
        if n%10000==0:p.db.commit();print('Consolidated',n,flush=True)
    p.db.commit();p.export()
    out=Path(args.output);reports=out/'reports';review=out/'review';review.mkdir(exist_ok=True)
    (review/'ai_review.jsonl').write_text(''.join(dumps(r)+'\n' for r in review_entries),encoding='utf-8')
    (reports/'validation_evidence.json').write_text(json.dumps({
        'historical_audit':str(report_path),'historical_audit_finalized_utc':audit['finalized_utc'],
        'historical_scope':audit['scope'],'historical_image_decode_count':audit['totals']['images_decoded'],
        'fresh_or_historical_asset_grouping':dict(evidence_counts),
        'fresh_complete_pixel_scan':False,'complete_cross_source_pixel_deduplication':False,
        'limitation':'Historical checks reused; no claim that every SHA or decode was recomputed today. Unverified ZIP CRC matches are not merged. Exact shared locators, saved verified byte hashes and available fresh pixel hashes are used.'},indent=2),encoding='utf-8')
    cpath=reports/'coverage.json';coverage=json.loads(cpath.read_text(encoding='utf-8'))
    coverage['validation_mode']='historical_full_audit_plus_partial_fresh_pixel_validation'
    coverage['fresh_complete_pixel_scan']=False
    coverage['ai_review']={'records':len(review_entries),'human_validated':False,
        'filled_fields':sum(len(x['filled_fields']) for x in review_entries),
        'disagreement_or_abstention_events':sum(len(x['disagreements']) for x in review_entries)}
    coverage['limitations'].append('Exact grouping uses historical byte hashes/shared locators and available pixel hashes; remaining cross-source ZIP image equivalence is not fully verified.')
    cpath.write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding='utf-8')
    with (reports/'SUMMARY.md').open('a',encoding='utf-8') as f:
        f.write('\nValidation reused the completed 2026-10-29 full audit, with partial fresh pixel checks.\n')
        f.write('Full fresh pixel deduplication of every image is NOT complete. Unverified ZIP CRC candidates are not merged.\n')
        f.write(f'AI-reviewed sample: {len(review_entries)} records; not independently human validated.\n')
    for file in ['mapping_policy.json','corpus_schema.json']:
        (out/file).write_bytes((Path(__file__).parent/file).read_bytes())
    p.db.close()
    for z in p.zips.values():z.close()
    print('FINALIZED',coverage['unique_content_context_records'],'records',flush=True)

if __name__=='__main__':main()
