"""Synthetic CPU checks for the laptop pilot; never load Qwen or access Drive."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest


class LaptopTests(unittest.TestCase):
    def test_configuration_inheritance(self):
        import json
        from experiments.facebook.common import load_config
        with tempfile.TemporaryDirectory() as directory:
            parent = {"schema_version": 1, "model": {}, "data": {}, "paths": {},
                      "training": {"lora_rank": 16, "epochs": 1}, "baseline": {}, "wsp": {}}
            (Path(directory) / "parent.json").write_text(json.dumps(parent), encoding="utf-8")
            child = {"extends": "parent.json", "training": {"lora_rank": 4}}
            child_path = Path(directory) / "child.json"
            child_path.write_text(json.dumps(child), encoding="utf-8")
            cfg = load_config(child_path)
            self.assertEqual(cfg["training"], {"lora_rank": 4, "epochs": 1})

    def test_cpu_head_keeps_input_gradients_and_freezes_weights(self):
        try:
            import torch
            import accelerate
        except ImportError:
            self.skipTest("torch/accelerate are not installed")
        from experiments.facebook.train_laptop import cpu_output_head
        wrapped = cpu_output_head(torch.nn.Linear(3, 5))
        hidden = torch.randn(2, 3, requires_grad=True)
        wrapped(hidden).square().mean().backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(bool(torch.isfinite(hidden.grad).all()))
        self.assertTrue(bool((hidden.grad != 0).any()))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in wrapped.parameters()))

    def test_response_suffix_loss_matches_full_masked_causal_loss(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from experiments.facebook.train_laptop import response_loss
        logits = torch.arange(1 * 6 * 5, dtype=torch.float32).reshape(1, 6, 5) / 7
        labels = torch.tensor([[-100, -100, -100, 2, 3, 1]])
        class Stub:
            def __call__(self, **kwargs):
                return SimpleNamespace(logits=logits[:, -kwargs["logits_to_keep"]:, :])
        batch = {"labels": labels.clone(), "input_ids": torch.ones(1, 6, dtype=torch.long)}
        actual = response_loss(Stub(), batch)
        expected = torch.nn.functional.cross_entropy(logits[:, :-1, :].reshape(-1, 5), labels[:, 1:].reshape(-1), ignore_index=-100)
        self.assertTrue(torch.allclose(actual, expected))
        self.assertTrue(torch.equal(batch["labels"], labels))


if __name__ == "__main__":
    unittest.main()
