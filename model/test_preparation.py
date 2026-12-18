"""Preparation checks with synthetic records/tokens. No pretrained weights or training."""
import json
from pathlib import Path
import tempfile
import unittest

from model.architectures import make_messages, Context, parse_prediction, fuse_scores
from model.data import HarmonisedDataset, validate_partitions
from model.storage import settings, new_run
from model.sft import ResponseOnlyCollator, build_trainer


class PreparationTests(unittest.TestCase):
    def test_context_and_strict_predictions(self):
        baseline = make_messages("image")
        self.assertNotIn("neutral_visual_description", baseline[0]["content"][1]["text"])
        with self.assertRaises(ValueError):
            make_messages("image", architecture="B")
        enriched = make_messages("image", architecture="B", context=Context(ocr="visible text", provenance="ocr-v1"))
        self.assertIn("visible text", enriched[0]["content"][1]["text"])
        self.assertIsNone(parse_prediction('I think it is non-hateful'))
        self.assertEqual(parse_prediction('{"label":"hateful"}')["label"], "hateful")
        with self.assertRaises(ValueError):
            fuse_scores(.3, .9, alpha=.5, threshold=.5, calibration_manifest={"fit_split": "test"})
        self.assertEqual(fuse_scores(.3, .9, alpha=.5, threshold=.5, calibration_manifest={"fit_split":"val"})["label"], "hateful")

    def test_nulls_provenance_dedup_and_split_leakage(self):
        cfg = {"task":"labels.identity_hate"}
        def record(i, split, label, group, provenance="source_mapping"):
            return {"id":i,"source_dataset":"synthetic","split":split,"image_group_id":group,
                "labels":{"identity_hate":label},"annotation":{"field_sources":{"labels.identity_hate":provenance}}}
        rows = [record("1","train",True,"a"),record("2","train",False,"b"),
                record("3","train",None,"c"),record("4","train",True,"d","ai_review"),
                record("5","val",True,"e"),record("6","val",False,"b")]
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"data.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows),encoding="utf-8")
            train=HarmonisedDataset([p],cfg,split="train")
            val=HarmonisedDataset([p],cfg,split="val")
            self.assertEqual(len(train),2)
            self.assertEqual(train.counts["unknown"],1)
            self.assertEqual(train.counts["excluded_ai"],1)
            self.assertEqual(train.record(0)["id"],"1")
            with self.assertRaisesRegex(ValueError,"cross train/val"):
                validate_partitions(train,val)

    def test_response_mask_and_visual_truncation_guard(self):
        import torch
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                ids=[1,99,99,2] + ([7,8,3] if len(messages)>1 else [])
                return {"input_ids":torch.tensor([ids]),"attention_mask":torch.ones(1,len(ids),dtype=torch.long),
                    "pixel_values":torch.ones(1,3,2,2)}
        item={"image":"synthetic", "label":False}
        batch=ResponseOnlyCollator(Processor())([item])
        self.assertEqual(batch["labels"].tolist(),[[-100,-100,-100,-100,7,8,3]])
        self.assertIn("pixel_values",batch)
        with self.assertRaises(ValueError):
            ResponseOnlyCollator(Processor(),max_length=5)([item])
        with self.assertRaises(ValueError):
            ResponseOnlyCollator(Processor())([{**item,"label":None}])

    def test_training_disabled_and_unique_run_paths(self):
        cfg=settings()
        self.assertFalse(cfg["training_enabled"])
        with self.assertRaisesRegex(RuntimeError,"disabled"):
            build_trainer(None,None,"qwen3_vl_8b",None,None,cfg)
        with tempfile.TemporaryDirectory() as temp:
            cfg={**cfg,"weights_root":str(Path(temp)/"WEIGHTS")}
            a=new_run("model",["MAMI","FHM"],"lora_lm",cfg)
            b=new_run("model",["MAMI","FHM"],"lora_lm",cfg)
            self.assertNotEqual(a,b)
            self.assertIn("FHM__MAMI",a.parts)


if __name__ == "__main__":
    unittest.main()
