"""Fetch an image and its full normalized JSON record by normalized/canonical ID."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("MEME_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser()

import sqlite3
import zipfile
from contextlib import closing

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
DATASETS = ['FHM_FHM-FG', 'MAMI', 'PrideMM', 'ToxicTAGS', 'CrisisHateMM',
            'MIMIC', 'MMHS150K', 'HatReD', 'HarMeme', 'MultiOFF', 'GuardHarMem']


def _source(identifier, corpus):
    import re
    if identifier.startswith('meme_'):
        return corpus / 'master_corpus.jsonl'
    for dataset in DATASETS:
        prefix = re.sub('[^a-z0-9]+', '_', dataset.lower()).strip('_') + '_'
        if identifier.startswith(prefix):
            return corpus / 'normalized' / (dataset + '.jsonl')
    raise KeyError(f'Unknown normalized ID {identifier!r}; include its dataset prefix.')


def _record(identifier, source, index_path):
    """Local byte-offset index: stream each JSONL once; never load the corpus."""
    stat = source.stat()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(index_path, timeout=60)) as db, db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY,size INTEGER,mtime INTEGER);
            CREATE TABLE IF NOT EXISTS offsets(path TEXT,id TEXT,position INTEGER,
                PRIMARY KEY(path,id));
        ''')
        key = str(source.resolve())
        stamp = (stat.st_size, stat.st_mtime_ns)
        old = db.execute('SELECT size,mtime FROM files WHERE path=?', (key,)).fetchone()
        if old != stamp:
            db.execute('DELETE FROM offsets WHERE path=?', (key,))
            with source.open('rb') as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    db.execute('INSERT INTO offsets VALUES(?,?,?)', (key,row['id'],offset))
            after = source.stat()
            if (after.st_size, after.st_mtime_ns) != stamp:
                raise RuntimeError('Corpus changed while indexing; retry after export finishes.')
            db.execute('INSERT OR REPLACE INTO files VALUES(?,?,?)', (key,*stamp))
        found = db.execute('SELECT position FROM offsets WHERE path=? AND id=?',
                           (key,identifier)).fetchone()
        if found is None:
            raise KeyError(f'{identifier!r} was not found in {source.name}')
        with source.open('rb') as stream:
            stream.seek(found[0])
            record = json.loads(stream.readline())
        if record['id'] != identifier:
            raise RuntimeError('Stale lookup index; source changed during lookup. Retry.')
        return record


def _within(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Image path escapes the dataset root')
    return path


def _image(locator, root):
    if isinstance(locator, str):
        raw = _within(root, locator).read_bytes()
    elif isinstance(locator, dict) and set(locator) == {'archive','member'}:
        archive = _within(root, locator['archive'])
        # Reuse a matching temporary local ZIP when available; do not extract it.
        stem = hashlib.sha256(locator['archive'].encode()).hexdigest()[:20]
        cached = HERE / 'cache' / 'archive_cache' / (stem + '.zip')
        metadata = cached.with_suffix('.json')
        if cached.exists() and metadata.exists():
            info = json.loads(metadata.read_text(encoding='utf-8'))
            stat = archive.stat()
            if (info == {'source':locator['archive'],'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
                    and cached.stat().st_size == stat.st_size):
                archive = cached
        with zipfile.ZipFile(archive) as zipped:
            raw = zipped.read(locator['member'])
    else:
        raise ValueError('Unsupported image locator')
    with Image.open(io.BytesIO(raw)) as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
        image.load()
    return image


def get_meme(identifier: str, *, data_root=DATA_ROOT, corpus_dir=None, index_path=None):
    """Return ``(PIL_image, record_dict)`` for a source ID or canonical ``meme_`` ID.

    Example: ``image, record = get_meme('mami_16079.jpg')``.
    The record is the actual stored JSON, including nulls and original annotations.
    First lookup indexes the relevant JSONL; later lookups seek directly to its row.
    An export that changes file size or modification time triggers reindexing.
    Only Pillow and Python's standard library are required. Missing/broken images
    raise an error instead of returning a substitute image.
    """
    if not isinstance(identifier, str) or not identifier:
        raise ValueError('A nonempty normalized ID is required')
    root = Path(data_root).resolve()
    corpus = Path(corpus_dir).resolve() if corpus_dir else root / 'MEME DATASET HARMONISED'
    index = Path(index_path) if index_path else HERE / 'cache' / 'lookup.sqlite'
    record = _record(identifier, _source(identifier, corpus), index)
    return _image(record['image'], root), record
