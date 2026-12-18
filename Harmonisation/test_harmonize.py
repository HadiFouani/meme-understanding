import copy
import io
import json
import unittest
import sqlite3
from harmonize import jsonmap, merge, clean, Pipeline
from annotate_local import LABELS, PHENOMENA, IDENTITIES


def record(value=None, split='train'):
    return {'id':'x','source_dataset':'source','dataset_domain':'generic','ref':[],
      'split':split,'text':'hello','context_text':None,'description':None,
      'labels':{k:value if k=='identity_hate' else None for k in LABELS},
      'phenomena':dict.fromkeys(PHENOMENA),'target':{'entity_type':None,
        'identity_categories':dict.fromkeys(IDENTITIES),'identity_groups':None},
      'attack_types':None,'auxiliary_labels':{},'annotation':{'conflicts':[],
        'mapping_rules':[],'field_sources':{},'unresolved_reasons':[],'review_status':'source_mapping_only'}}


class HarmonizationTests(unittest.TestCase):
    def test_incremental_mapping(self):
        values={str(i):{'text':'text '+('long '*2000), 'labels':[0,1,2]} for i in range(300)}
        self.assertEqual(dict(jsonmap(io.StringIO(json.dumps(values)))),values)

    def test_conflicts_persist_without_majority_of_copies(self):
        original=record(True)
        changed=record(False)
        result=merge(original,changed)
        result=merge(result,record(True))
        self.assertIsNone(result['labels']['identity_hate'])
        self.assertTrue(original['labels']['identity_hate'])
        self.assertTrue(result['annotation']['conflicts'])

    def test_no_global_negative_from_missing(self):
        r=merge(record(None),record(True))
        self.assertTrue(r['labels']['identity_hate'])
        self.assertIsNone(r['labels']['offensive'])

    def test_split_conflict_is_never_train(self):
        r=merge(record(split='train'),record(split='test'))
        self.assertEqual(r['split'],'conflict')
        self.assertEqual(merge(r,record(split='train'))['split'],'conflict')

    def test_text_preserves_semantic_cues(self):
        self.assertEqual(clean('  NOT\n"hate" 😃  '),'NOT "hate" 😃')

    def test_mami_filename_collision_resolves_official_partition(self):
        p=Pipeline.__new__(Pipeline);p.db=sqlite3.connect(':memory:')
        p.db.execute('CREATE TABLE assets(ds TEXT,name TEXT,stem TEXT,loc TEXT)')
        for part in ['test','training']:
            locator={'archive':'MAMI/images.zip','member':part+'_images/15004.jpg'}
            p.db.execute('INSERT INTO assets VALUES(?,?,?,?)',('MAMI','15004.jpg','15004',json.dumps(locator)))
        self.assertEqual(p.image('MAMI','15004.jpg','train')['member'],'training_images/15004.jpg')
        self.assertEqual(p.image('MAMI','15004.jpg','test')['member'],'test_images/15004.jpg')
        p.db.close()

    def test_review_provenance_survives_annotation_join(self):
        a,b=record(),record()
        b['annotation']['ai_reviews']=[{'sample_id':'review_01'}]
        self.assertEqual(merge(a,b)['annotation']['ai_reviews'],[{'sample_id':'review_01'}])

    def test_entity_conflict_does_not_resurrect_after_third_copy(self):
        a,b,c=record(),record(),record()
        a['target']['entity_type']='individual';b['target']['entity_type']='community'
        c['target']['entity_type']='individual'
        self.assertIsNone(merge(merge(a,b),c)['target']['entity_type'])


if __name__=='__main__':unittest.main()
