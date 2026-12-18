"""Trace Qwen's binary decision, perturb internal weights, then test one frozen edit."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .baseline import inference_protocol
from .common import environment_metadata, file_sha256, load_config, new_run, write_json, write_jsonl
from .data import load_image
from .prompts import messages
from .runtime import load_qwen
from .wsp import apply_patch, tensor_sha256
from .wsp_readout import (HERE, Reader, capabilities, compare, frozen_rows, holdout, metrics,
                          near, series, subgroup_regressions)

PREFIX = '{"label":'
RULES = {
    "train": "Disjoint 24 / 16 / 16 balanced train samples for tracing, whole-tensor perturbations and channel-group tests.",
    "trace": "Fixed unlabelled JSON prefix. Project the residual stream at the label slot through final normalization "
             "and the difference of the two digit output rows before attention, after attention and after the MLP.",
    "screen": "Per branch type, probe the highest mean absolute trace change, largest paired image-dependent change "
              "(next distinct tensor) and lowest mean absolute change. Also probe all four vision merger norm gains. "
              "Scale each entire gain vector up by 4%, re-run all layers and rank by mean absolute final margin change.",
    "refine": "In the strongest tested tensor, split coordinates into eight contiguous groups. Independently scale "
              "each group by +4% and -4%. Choose up to two distinct groups/directions by class-balanced reduction "
              "in binary negative log-likelihood. If none improves training loss, test the least detrimental group.",
    "evaluate": "Freeze one edit before any validation inference. Compare free generation for base, edit and a "
                "same-tensor random-coordinate control with identical factors. Use 32 fresh dev memes excluding the "
                "old baseline and all training samples by pixel/group/dHash/text screening. Reuse prior paired gates. "
                "If shortlisted, require superiority over the control and a second independent dev sample, reproducible "
                "labels, capability probes and subgroup checks. Keep the original if evidence is insufficient.",
    "max_seconds": 1800, "seed": 4829, "final_test_used": False,
}


def sample_train(pool, excluded, size, salt):
    found = []
    for label in (0, 1):
        selected = []
        ordered = sorted((r for r in pool if r["label"] == label),
                         key=lambda r: hashlib.sha256((salt + r["id"]).encode()).digest())
        for row in ordered:
            if not any(near(row, r) for r in [*excluded, *found, *selected]):
                selected.append(row)
                if len(selected) == size // 2:
                    break
        if len(selected) != size // 2:
            raise ValueError("Insufficient disjoint training examples")
        found.extend(selected)
    return found


def encode(reader, row, mode):
    image = load_image(row, reader.cfg) if mode == "image_text" else None
    try:
        chat = messages(image, row["text"], input_mode=mode)
        batch = reader.processor.apply_chat_template(chat, tokenize=True, return_dict=True,
                                                     return_tensors="pt", add_generation_prompt=True)
    finally:
        if image is not None:
            image.close()
    suffix = reader.processor.tokenizer.encode(PREFIX, add_special_tokens=False)
    ids = batch["input_ids"]
    for key, value in list(batch.items()):
        if key == "input_ids":
            extra = ids.new_tensor([suffix])
        elif key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
            extra = value.new_full((1, len(suffix)), int(key == "attention_mask"))
        elif key in ("pixel_values", "image_grid_thw"):
            continue
        else:
            raise ValueError(f"Unhandled processor field {key}")
        batch[key] = torch.cat((value, extra), dim=1)
    if batch["input_ids"].shape[1] > reader.cfg["model"]["max_input_tokens"]:
        raise ValueError("Trace prompt exceeds the context budget")
    return dict(batch)


class Trace:
    def __init__(self, reader):
        self.reader = reader
        self.layers = reader.model.model.language_model.layers
        self.device = reader.norm.weight.device
        self.readout = torch.from_numpy(reader.readout).to(self.device)
        self.gain_readout = reader.norm.weight.detach().float() * self.readout
        self.eps = reader.norm.variance_epsilon
        self.forwards = 0
        self.names = [f"model.language_model.layers.{i}.{name}.weight" for i in range(len(self.layers))
                      for name in ("input_layernorm", "post_attention_layernorm")]

    @torch.inference_mode()
    def run(self, inputs, *, trace=False, check_head=False):
        scores, changes = [], []
        for batch in inputs:
            if time.monotonic() > self.reader.deadline:
                raise TimeoutError("Local experiment time cap reached")
            data = {k:v.to(self.device) for k,v in batch.items()}
            residuals = []
            def pre(module, args):
                residuals.append(args[0][0, -1].detach().clone())
            def post(module, args, output):
                residuals.append(output[0, -1].detach().clone())
            with ExitStack() as stack:
                if trace:
                    for layer in self.layers:
                        stack.callback(layer.input_layernorm.register_forward_pre_hook(pre).remove)
                        stack.callback(layer.post_attention_layernorm.register_forward_pre_hook(pre).remove)
                        stack.callback(layer.register_forward_hook(post).remove)
                last = self.reader.model.model(**data, use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
            margin = float(last[0,0].float() @ self.readout)
            if check_head:
                logits = self.reader.model.lm_head(last)[0,0,self.reader.digits].float()
                if abs(float(logits[1] - logits[0]) - margin) > .15:
                    raise RuntimeError("Digit margin failed live LM-head check")
            scores.append(margin)
            self.forwards += 1
            if trace:
                states = torch.stack(residuals).float()
                lens = (states @ self.gain_readout) * torch.rsqrt(states.square().mean(1) + self.eps)
                triplets = lens.cpu().numpy().reshape(len(self.layers), 3)
                if abs(float(triplets[-1, -1]) - margin) > .15:
                    raise RuntimeError("Last layer trace does not reconstruct the final margin")
                changes.append(triplets)
        values = np.asarray(scores, dtype=float)
        if not np.isfinite(values).all() or (trace and not np.isfinite(changes).all()):
            raise RuntimeError("Non-finite score or trace")
        return values, np.asarray(changes)


def make_patch(run, tag, reader, name, indices, factors):
    parameter = reader.model.get_parameter(name).detach()
    positions = torch.as_tensor(indices, device=parameter.device)
    scaled = parameter.clone()
    scaled[positions] *= torch.as_tensor(factors, dtype=parameter.dtype, device=parameter.device)
    changed = int((scaled != parameter).sum())
    path = run / "patches" / (tag + ".json")
    write_json(path, {"schema_version":1, "base_model":{k:reader.cfg["model"][k] for k in ("repo_id", "revision")},
                      "edits":[{"parameter":name, "operation":"scale", "original_sha256":tensor_sha256(parameter),
                                "indices":list(map(int, indices)), "values":list(map(float, factors))}],
                      "changed":changed, "relative_l2":float((scaled.float()-parameter.float()).norm()/parameter.float().norm())})
    return path


def measure_effect(run, tag, tracer, inputs, baseline, labels, name, indices, factors):
    reader = tracer.reader
    path = make_patch(run, tag, reader, name, indices, factors)
    with apply_patch(reader.model, path, reader.cfg, include_vision_mergers=True):
        scores, _ = tracer.run(inputs)
    shift = scores - baseline
    signed = 2 * np.asarray(labels) - 1
    loss_gain = np.logaddexp(0., -signed * baseline) - np.logaddexp(0., -signed * scores)
    return {"name":name, "patch":path.name, "scores":scores.tolist(), "signed_shifts":shift.tolist(),
            "mean_abs_shift":float(np.abs(shift).mean()), "median_abs_shift":float(np.median(np.abs(shift))),
            "loss_gain":float(np.mean([loss_gain[signed == sign].mean() for sign in (-1, 1)])),
            "conditional_flips":int(((baseline > 0) != (scores > 0)).sum())}


def rank_traces(run, tracer, rows):
    changes, scores = {}, {}
    for mode in ("image_text", "text_only"):
        print(f"Tracing 36 layers on {len(rows)} training memes: {mode}", flush=True)
        batches = [encode(tracer.reader, r, mode) for r in rows]
        scores[mode], states = tracer.run(batches, trace=True, check_head=True)
        changes[mode] = np.diff(states, axis=2).reshape(len(rows), -1)
        write_jsonl(run / f"traces_{mode}.jsonl", [
            {"id":r["id"], "label":r["label"], "final_margin":float(score), "before_after_attention_after_mlp":s.tolist()}
            for r,score,s in zip(rows,scores[mode],states)])
    full = changes["image_text"]
    influence = np.abs(full).mean(0)
    visual = np.abs(full - changes["text_only"]).mean(0)
    wrong = (scores["image_text"] > 0) != np.asarray([r["label"] for r in rows])
    ranking = [{"name":n,"mean_abs_lens_change":float(influence[i]),"mean_abs_image_text_difference":float(visual[i]),
                "mean_abs_on_errors":float(np.abs(full[wrong,i]).mean()) if wrong.any() else None,
                "mean_abs_on_correct":float(np.abs(full[~wrong,i]).mean()) if (~wrong).any() else None}
               for i,n in enumerate(tracer.names)]
    write_json(run / "branch_trace_ranking.json", sorted(ranking, key=lambda x:-x["mean_abs_lens_change"]))
    shortlist = []
    for parity in (0,1):
        available = list(range(parity, len(influence), 2))
        strongest = max(available, key=lambda i:influence[i])
        available.remove(strongest)
        image_sensitive = max(available, key=lambda i:visual[i])
        available.remove(image_sensitive)
        weakest = min(available, key=lambda i:influence[i])
        shortlist.extend(tracer.names[i] for i in (strongest, image_sensitive, weakest))
    return shortlist


def run_study(run, cfg, history, started):
    torch.set_num_threads(4)
    root = Path(cfg["data"]["manifest_dir"])
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "ready" or cfg["data"]["split_protocol"] != "official":
        raise ValueError("A frozen official split is required")
    old_val = frozen_rows(cfg, manifest, "baseline_val")
    pool = frozen_rows(cfg, manifest, "pilot_train")
    excluded = list(old_val)
    samples = {}
    for tag, size in (("trace",24), ("screen",16), ("refine",16)):
        samples[tag] = sample_train(pool, excluded, size, "trace-v1-" + tag)
        excluded.extend(samples[tag])
    history.update(data_manifest_sha256=file_sha256(root / "manifest.json"), inference_protocol=inference_protocol(cfg),
                   sample_ids={k:[r["id"] for r in rows] for k,rows in samples.items()})
    write_json(run / "history.json", history)
    model, processor = load_qwen(cfg)
    reader = Reader(model, processor, cfg, started + RULES["max_seconds"])
    tracer = Trace(reader)
    shortlist = rank_traces(run, tracer, samples["trace"])
    vision = model.model.visual
    shortlist.extend(["model.visual.merger.norm.weight", *[
        f"model.visual.deepstack_merger_list.{i}.norm.weight" for i in range(len(vision.deepstack_merger_list))]])
    history["screen_tensors"] = shortlist
    write_json(run / "history.json", history)
    rows = samples["screen"]
    inputs = [encode(reader, r, "image_text") for r in rows]
    base, _ = tracer.run(inputs)
    labels = [r["label"] for r in rows]
    screen = []
    for i,name in enumerate(shortlist):
        print(f"Measuring tensor {i+1}/{len(shortlist)}: {name}", flush=True)
        size = model.get_parameter(name).numel()
        effect = measure_effect(run, f"screen_{i}", tracer, inputs, base, labels, name, np.arange(size), np.full(size, 1.04))
        screen.append(effect)
        write_json(run / "tensor_interventions.json", {"base":base.tolist(),"ids":history["sample_ids"]["screen"],
                                                      "labels":labels, "results":screen})
    best = max(screen, key=lambda e:e["mean_abs_shift"])
    name = best["name"]
    print("Testing groups within " + name, flush=True)
    rows = samples["refine"]
    inputs = [encode(reader, r, "image_text") for r in rows]
    base, _ = tracer.run(inputs)
    labels = [r["label"] for r in rows]
    size = model.get_parameter(name).numel()
    groups = np.array_split(np.arange(size), 8)
    effects = []
    for i, group in enumerate(groups):
        for factor in (.96, 1.04):
            e = measure_effect(run, f"group_{i}_{round(100*factor)}", tracer, inputs, base, labels, name,
                               group, np.full(len(group),factor))
            effects.append({**e, "group":i, "factor":factor})
        write_json(run / "group_interventions.json", {"base":base.tolist(),"ids":history["sample_ids"]["refine"],
                                                     "labels":labels,"results":effects})
    ordered = sorted(effects, key=lambda e:-e["loss_gain"])
    chosen = [ordered[0]]
    if chosen[0]["loss_gain"] > 0:
        second = next((e for e in ordered if e["group"] != chosen[0]["group"] and e["loss_gain"] > 0), None)
        if second:
            chosen.append(second)
    indices = np.concatenate([groups[e["group"]] for e in chosen])
    factors = np.concatenate([np.full(len(groups[e["group"]]),e["factor"]) for e in chosen])
    candidate = make_patch(run,"candidate",reader,name,indices,factors)
    random_indices = np.random.default_rng(RULES["seed"]).permutation(size)[:len(indices)]
    control = make_patch(run,"random_control",reader,name,random_indices,factors)
    history.update(parameter=name, candidate_groups=[{k:e[k] for k in ("group","factor","loss_gain")} for e in chosen],
                   actual_changed=json.loads(candidate.read_text())["changed"], parameters=sum(reader.counts.values()),
                   diagnostic_forwards=tracer.forwards, candidate_sha256=file_sha256(candidate),
                   control_sha256=file_sha256(control))
    write_json(run / "frozen_candidate.json", history)
    dev = frozen_rows(cfg, manifest, "val")
    validation = holdout(dev, excluded, "causal-trace-dev-v1")
    history["validation_ids"] = [r["id"] for r in validation]
    baseline,_ = series(run,"validation_original",reader,validation)
    predictions = {}
    for tag,path in (("candidate",candidate),("control",control)):
        with apply_patch(model,path,cfg,include_vision_mergers=True):
            predictions[tag],_ = series(run,"validation_"+tag,reader,validation)
        history[tag] = compare(baseline,predictions[tag])
        write_json(run / "history.json",history)
    history.update(selected="original", generalization_tested=False, weights_restored=True)
    if history["candidate"]["passes"] and history["candidate"]["delta_macro_f1"] > history["control"]["delta_macro_f1"]:
        confirm = holdout(dev, [*excluded,*validation], "causal-trace-confirm-v1")
        before,_ = series(run,"confirmation_original",reader,confirm)
        cap_base = capabilities(reader)
        with apply_patch(model,candidate,cfg,include_vision_mergers=True):
            after,_ = series(run,"confirmation_candidate",reader,confirm)
            repeat,_ = series(run,"confirmation_repeat",reader,confirm)
            cap_edit = capabilities(reader)
        c = compare(before,after)
        groups_eval = subgroup_regressions(confirm,before,after)
        stable = [r["prediction"] for r in after] == [r["prediction"] for r in repeat]
        history.update(confirmation=c, reproducible=stable, capability_before=cap_base, capability_after=cap_edit,
                       confirmation_subgroups=groups_eval, generalization_tested=True)
        if c["passes"] and stable and all(not a["correct"] or b["correct"] for a,b in zip(cap_base,cap_edit)) and all(
                delta>=0 for count,delta in groups_eval.values() if count>=3):
            history["selected"] = "candidate"
    history.update(generation_forwards=reader.calls, peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   status="complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-wsp",action="store_true",required=True)
    parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    cfg = load_config(HERE / "config.laptop.json")
    run = new_run(cfg,"wsp_trace")
    print(f"Run: {run}",flush=True)
    started = time.monotonic()
    h = {"status":"started","rules":RULES,"environment":environment_metadata()}
    (run / "wsp_trace.py").write_bytes(Path(__file__).read_bytes())
    write_json(run / "history.json",h)
    try:
        run_study(run,cfg,h,started)
    except Exception as exc:
        h.update(status="incomplete",error=repr(exc))
        raise
    finally:
        h["wall_seconds"] = time.monotonic()-started
        write_json(run / "history.json",h)
    print("Selected: " + h["selected"],flush=True)


if __name__ == "__main__":
    main()
