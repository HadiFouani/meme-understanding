import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import io
from PIL import Image
from lookup import get_meme


class LookupTests(unittest.TestCase):
    def test_zip_source_and_canonical_lookup_and_reindex(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root=Path(directory);corpus=root/'MEME DATASET HARMONISED'
            (corpus/'normalized').mkdir(parents=True)
            buffer=io.BytesIO();Image.new('RGB',(12,9),'blue').save(buffer,'PNG')
            with zipfile.ZipFile(root/'images.zip','w') as z:z.writestr('one.png',buffer.getvalue())
            row={'id':'mami_example','image':{'archive':'images.zip','member':'one.png'},
                 'description':None,'labels':{'identity_hate':None},'ref':[{'original_id':'original'}]}
            source=corpus/'normalized/MAMI.jsonl'
            source.write_text(json.dumps(row)+'\n',encoding='utf-8')
            options={'data_root':root,'index_path':root/'index.sqlite'}
            image,record=get_meme(row['id'],**options)
            self.assertEqual(image.size,(12,9));self.assertEqual(record,row)
            row['text']='Updated row with different length'
            source.write_text(json.dumps(row)+'\n',encoding='utf-8')
            self.assertEqual(get_meme(row['id'],**options)[1],row)
            row['id']='meme_canonical'
            (corpus/'master_corpus.jsonl').write_text(json.dumps(row)+'\n',encoding='utf-8')
            self.assertEqual(get_meme(row['id'],**options)[1],row)
            with self.assertRaises(KeyError):get_meme('mami_missing',**options)


if __name__=='__main__':unittest.main()
