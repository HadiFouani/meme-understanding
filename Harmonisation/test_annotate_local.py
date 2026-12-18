import argparse
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import zipfile

from PIL import Image
import annotate_local as a


def proposal():
    return {'labels': {k: False for k in a.LABELS},
            'phenomena': {k: None for k in a.PHENOMENA},
            'topic': ['politics'], 'target': {'entity_type': 'individual',
                'identity_categories': {k: None for k in a.IDENTITIES}, 'identity_groups': None},
            'attack_types': [], 'review_needed': True, 'evidence': 'Test evidence',
            'abstention_reason': 'Identity uncertain'}


class AnnotationTests(unittest.TestCase):
    def test_unknown_preservation_and_field_provenance(self):
        original = {'id': '0001', 'labels': {'offensive': True}, 'topic': [],
                    'annotation': {'review_status': 'human_reviewed',
                                   'field_sources': {'labels.offensive': 'original_dataset'}},
                    'ref': [{'original_annotations': {'label': 1}}]}
        before = copy.deepcopy(original)
        result = a.apply_proposal(original, proposal(), {'model': 'fake'})
        self.assertEqual(original, before)
        self.assertTrue(result['labels']['offensive'])
        self.assertIsNone(result['phenomena'].get('racism'))
        self.assertEqual(result['topic'], [])
        self.assertEqual(result['ref'], original['ref'])
        self.assertEqual(result['annotation']['review_status'], 'human_reviewed')
        self.assertEqual(result['annotation']['field_sources']['labels.offensive'], 'original_dataset')
        self.assertEqual(result['annotation']['field_sources']['labels.identity_hate'], 'ai')
        self.assertEqual(result['annotation']['ai_attempts'][0]['disagreements'][0]['field'], 'labels.offensive')

    def test_invalid_booleans_and_unexpected_output(self):
        good = proposal()
        a.validate(good)
        good['labels']['identity_hate'] = 0
        with self.assertRaises(ValueError):
            a.validate(good)
        with self.assertRaises(ValueError):
            a.validate_input({'id': 'a', 'labels': {'identity_hate': 1}})
        good = proposal()
        good['unexpected'] = True
        with self.assertRaises(ValueError):
            a.validate(good)

    def test_zip_images_and_outside_root(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            buf = io.BytesIO()
            Image.new('RGB', (30, 15), 'white').save(buf, 'PNG')
            with zipfile.ZipFile(root / 'images.zip', 'w') as z:
                z.writestr('nested/0001.png', buf.getvalue())
            reader = a.ImageReader(root)
            try:
                data = reader.read({'archive': 'images.zip', 'member': 'nested/0001.png'})
                self.assertEqual(Image.open(io.BytesIO(data)).size, (30, 15))
                with self.assertRaises(ValueError):
                    reader.resolve('../outside.png')
            finally:
                reader.close()

    def test_http_streaming_cache_and_changed_input(self):
        calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                self.reply({'models': [{'name': 'qwen3-vl:4b', 'digest': 'sha256:test'}]})
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path == '/api/show':
                    self.reply({'capabilities': ['vision', 'completion']})
                else:
                    calls.append(body)
                    self.reply({'message': {'content': json.dumps(proposal())}, 'done_reason': 'stop'})
            def reply(self, obj):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(obj).encode())
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
                root = Path(folder)
                Image.new('RGB', (30, 20), 'white').save(root / 'image.png')
                record = {'id': '0001', 'image': 'image.png', 'text': 'A test',
                          'labels': {'offensive': True},
                          'ref': [{'source_dataset': 'DO_NOT_SEND', 'original_annotations': {'label': 1}}]}
                source = root / 'source.jsonl'
                source.write_text(json.dumps(record) + '\n', encoding='utf-8')
                args = argparse.Namespace(input=str(source), output=str(root / 'out.jsonl'),
                    data_root=str(root), cache=str(root / 'cache.sqlite'), max_side=1280,
                    url=f'http://127.0.0.1:{server.server_port}', timeout=10,
                    model='qwen3-vl:4b', max_tokens=1400, dry_run=False, resume=False, limit=20)
                first = a.run(args)
                self.assertEqual(first['model_calls'], 1)
                self.assertNotIn('DO_NOT_SEND', json.dumps(calls[0]))
                self.assertTrue(calls[0]['messages'][1]['images'])
                args.resume = True
                second = a.run(args)
                self.assertEqual(second['cached'], 1)
                self.assertEqual(len(calls), 1)
                record['text'] = 'Changed context'
                source.write_text(json.dumps(record) + '\n', encoding='utf-8')
                a.run(args)
                self.assertEqual(len(calls), 2)
                record['image'] = 'missing.png'
                source.write_text(json.dumps(record) + '\n', encoding='utf-8')
                errors = a.run(args)
                self.assertEqual(errors['errors'], 1)
                output = json.loads(Path(args.output).read_text(encoding='utf-8'))
                self.assertEqual(output['labels'], {'offensive': True})
                self.assertNotIn('identity_hate', output['labels'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()
