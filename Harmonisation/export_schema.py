"""Write the canonical record schema without loading any datasets."""
import json
from pathlib import Path
from annotate_local import LABELS, PHENOMENA, IDENTITIES, ENTITIES

def booleans(keys):
    return {'type':'object','properties':{k:{'type':['boolean','null']} for k in keys},
            'required':keys,'additionalProperties':False}

def string_list():return {'type':['array','null'],'items':{'type':'string'}}

SCHEMA={'$schema':'https://json-schema.org/draft/2020-12/schema',
    'title':'Meme corpus project_v1','type':'object',
    'required':['id','source_dataset','image','text','context_text','description','split',
                'dataset_domain','labels','phenomena','topic','target','attack_types','auxiliary_labels',
                'annotation','ref','image_validation','duplicate_group_id','image_group_id','canonical_id'],
    'properties':{
      'id':{'type':'string','minLength':1},'source_dataset':{'type':'string'},
      'image':{'oneOf':[{'type':'string','minLength':1},{'type':'object',
          'properties':{'archive':{'type':'string'},'member':{'type':'string'}},
          'required':['archive','member'],'additionalProperties':False}]},
      'text':{'type':['string','null']},'context_text':{'type':['string','null']},
      'description':{'type':['string','null']},
      'split':{'enum':['train','val','test','unassigned','conflict']},
      'dataset_domain':{'type':'string'},'labels':booleans(LABELS),'phenomena':booleans(PHENOMENA),
      'topic':string_list(),'attack_types':string_list(),
      'target':{'type':'object','required':['entity_type','identity_categories','identity_groups'],
          'properties':{'entity_type':{'enum':ENTITIES+[None]},
                        'identity_categories':booleans(IDENTITIES),'identity_groups':string_list()}},
      'auxiliary_labels':{'type':'object'},'annotation':{'type':'object',
          'required':['definition_version','field_sources','mapping_rules','conflicts','review_status'],
          'properties':{'definition_version':{'const':'project_v1'}}},
      'ref':{'type':'array','minItems':1,'items':{'type':'object',
          'required':['source_dataset','original_id','original_split','source_file','row_or_key','paper_url','original_annotations']}},
      'image_validation':{'type':'object','required':['status','error']},
      'duplicate_group_id':{'type':'string'},'image_group_id':{'type':['string','null']},
      'canonical_id':{'type':'string'}}}

if __name__=='__main__':
    path=Path(__file__).with_name('corpus_schema.json')
    path.write_text(json.dumps(SCHEMA,indent=2),encoding='utf-8')
    print(path)
