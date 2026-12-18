"""Apply the reviewer-identified MAMI scope refinement to completed staged rows.

Safe to run between adapter completion and grouping; image hashes are untouched.
"""
import json
from pathlib import Path
import sqlite3

def main():
    db=sqlite3.connect(Path(__file__).parent/'cache/harmonisation.sqlite',timeout=60)
    changed=0
    for key,data in db.execute("SELECT rkey,data FROM records WHERE ds='MAMI'").fetchall():
        r=json.loads(data)
        positives=[]
        for ref in r['ref']:
            a=ref['original_annotations']
            positive=int(a.get('misogynous',a.get('label',0)))==1
            if positive:positives.append(any(int(a.get(c,0))==1 for c in ['stereotype','objectification','violence']))
        if positives and not any(positives):
            for field in ['labels.identity_hate','target.identity_categories.sex','target.identity_groups']:
                node=r;parts=field.split('.')
                for part in parts[:-1]:node=node[part]
                node[parts[-1]]=None
                r['annotation']['field_sources'].pop(field,None)
            r['annotation']['mapping_rules']=[x for x in r['annotation']['mapping_rules']
                if x not in ['MAMI_positive_under_expanded_project_v1','MAMI_positive_women_target']]
            r['annotation']['unresolved_reasons'].append('Review refinement: body-shaming of a woman alone does not establish sex as the attack basis.')
            db.execute("UPDATE records SET data=? WHERE ds='MAMI' AND rkey=?",(json.dumps(r,ensure_ascii=False),key));changed+=1
    db.commit();db.close();print('Refined MAMI shaming-only records:',changed)

if __name__=='__main__':main()
