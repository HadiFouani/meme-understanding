import io
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from experiments.context import evaluate
from model.enrichment import cached, neutral
from model.architectures import make_messages
from model.data import HarmonisedDataset


class Image:
    size = (1, 1)

    def convert(self, mode):
        return self

    def tobytes(self):
        return b"rgb"


class ContextTest(unittest.TestCase):
    def test_selective_evidence(self):
        from experiments.selective import selective_context
        lines = [dict(text="words printed across the whole picture", confidence=.2)]
        page = dict(passage="Historical context", source="reference")
        ctx = selective_context(lines, lines[0]["text"], [page,page])
        self.assertEqual(ctx.ocr, lines[0]["text"])
        self.assertEqual(ctx.visual_description, "")
        self.assertEqual(len(ctx.retrieval_passages), 1)
        caption = "Two people are sitting next to a wooden fence."
        ctx = selective_context(lines, caption, [])
        self.assertIn(caption, make_messages(Image(),architecture="C",context=ctx)[0]["content"][1]["text"])
        lines[0]["confidence"] = .9
        self.assertFalse(selective_context(lines, caption, []).visual_description)

    def test_ablation_isolates_inputs(self):
        image = Image()
        data = dict(lines=[dict(text="Paris")], description="A tower", provenance="fixture")
        calls = []

        def classify(image, architecture, context):
            calls.append(None if architecture == "A" else
                         (context.ocr, context.visual_description, bool(context.retrieval_passages)))
            return dict(prediction={"label": "hateful"}, first_token_seconds=len(calls))

        with TemporaryDirectory() as folder:
            cache = Path(folder)
            cached(image, cache, lambda im: data)
            scores = evaluate([dict(image=image, label=True, record=dict(id="id"))], classify,
                              cache, [dict(keywords=["Paris"], passage="Capital", source="Atlas")],
                              io.StringIO(), ablate=True)
        self.assertEqual(calls, [None, None, ("Paris", "", False), ("", "A tower", False),
                                 ("Paris", "A tower", False), ("Paris", "A tower", True)])
        self.assertEqual(scores["mean_decision_seconds"]["A"], 2)

    def test_external_evidence(self):
        from unittest.mock import patch
        from model.retrieval import retrieve
        image = Image()
        data = dict(lines=[dict(text="trojan horse")], description="A horse", provenance="fixture")
        page = dict(title="Trojan Horse", passage="A wooden horse", source="https://en.wikipedia.org/wiki/Trojan_Horse")
        with TemporaryDirectory() as folder, patch("model.retrieval.fetch", return_value=page) as fetch:
            root = Path(folder)
            cached(image, root / "cache", lambda im: data)
            retrieve(data, root / "wikipedia", online=True)
            calls = []

            def classify(image, architecture, context):
                calls.append(context)
                return dict(prediction=None)

            evaluate([dict(image=image, label=True, record=dict(id="id", ref="Adolf Hitler"))],
                     classify, root / "cache", [], io.StringIO(), wikipedia=True)
            fetch.assert_called_once_with("Trojan Horse")
            self.assertIsNone(calls[0])
            self.assertIn(page["source"], calls[1].retrieval_passages[0])

    def test_harmonized_selection(self):
        from PIL import Image as PILImage
        with TemporaryDirectory() as folder:
            root = Path(folder)
            PILImage.new("RGB", (12, 14)).save(root / "sample.png")
            task = "labels.identity_hate"
            source = root / "sample.jsonl"
            with source.open("w") as stream:
                for i, (label, origin) in enumerate([(True, "source_mapping"),
                                                       (False, "ai"), (None, "source_mapping")]):
                    print(json.dumps(dict(id=str(i), image="sample.png", split="val",
                          source_dataset="fixture", labels=dict(identity_hate=label),
                          annotation=dict(field_sources={task: origin}))), file=stream)
            ds = HarmonisedDataset([source], dict(data_root=folder, task=task), split="val")
            self.assertEqual(len(ds), 1)
            self.assertEqual(ds[0]["image"].size, (12, 14))
            self.assertTrue(ds[0]["label"])

    def test_paired(self):
        image = Image()
        sample = dict(image=image, label=True, record=dict(id="id", description="GOLD"))
        knowledge = [dict(keywords=["Paris"], passage="Capital of France", source="Atlas")]
        prompts = []

        def classifier(original, **options):
            content = make_messages(original, **options)[0]["content"]
            self.assertIs(content[0]["image"], image)
            prompts.append(content[1]["text"])
            return dict(prediction={"label": "hateful"} if options["context"] else None)

        with TemporaryDirectory() as folder:
            cache = Path(folder)
            cached(image, cache, lambda im: dict(lines=[dict(text="Paris")],
                   description="A tower", provenance="fixture"))
            scores = evaluate([sample], classifier, cache, knowledge, io.StringIO())
        self.assertNotIn("GOLD", "".join(prompts))
        self.assertNotIn("Paris", prompts[0])
        for term in ("Paris", "A tower", "Capital of France"):
            self.assertIn(term, prompts[1])
        self.assertEqual(scores["A"]["invalid_count"], 1)
        self.assertEqual(scores["B_minus_A"]["accuracy"], 1)
        self.assertIsNone(scores["B"]["macro_f1"])

    def test_reject_verdict(self):
        with self.assertRaises(ValueError):
            neutral("This is non-hateful.")
