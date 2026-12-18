"""Adapter placement regression checks; no model, GPU, Drive or network."""
import unittest

from experiments.facebook.runtime import peft_device_map


class AdapterPlacementTests(unittest.TestCase):
    def test_laptop_placement_keeps_all_decoder_layers_on_gpu(self):
        placement = peft_device_map({"model": 0, "lm_head": "cpu"})
        self.assertEqual(placement, {"base_model.model.model": 0, "base_model.model.lm_head": "cpu"})
        for parameter in ("base_model.model.model.language_model.layers.35.self_attn.q_proj.lora_A.default.weight",
                          "base_model.model.model.visual.blocks.0.attn.qkv.weight"):
            matches = [key for key in placement if parameter == key or parameter.startswith(key + ".")]
            self.assertTrue(matches)
            self.assertEqual(placement[max(matches, key=len)], 0)
        self.assertNotIn("disk", placement.values())

    def test_single_gpu_map_covers_the_entire_wrapped_model(self):
        self.assertEqual(peft_device_map({"": 0}), {"base_model.model": 0})

    def test_refuses_automatic_or_disk_placement(self):
        with self.assertRaises(ValueError):
            peft_device_map({})
        with self.assertRaises(ValueError):
            peft_device_map({"model": "disk", "lm_head": "cpu"})


if __name__ == "__main__":
    unittest.main()
