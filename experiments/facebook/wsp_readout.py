"""Bounded offline WSP study. Run with --execute-wsp from the repository root."""
import argparse
from collections import Counter
from contextlib import nullcontext
from difflib import SequenceMatcher
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from .baseline import inference_protocol
from .checkpoint_cache import checkpoint_location
from .common import environment_metadata, file_sha256, load_config, new_run, read_jsonl, write_json
from .data import load_image
from .metrics import classification_metrics
from .prompts import messages
from .runtime import generate, load_qwen
from .wsp import apply_patch, tensor_sha256

HERE = Path(__file__).resolve().parent
TENSOR = "model.language_model.norm.weight"
BASE_RUN = "20261126T164935Z_416cec56"
BUDGET_SECONDS = 1800
RULES = {
    "exploration": "Matched training examples, excluding near-matches to fixed validation.",
    "validation": "All 32 frozen baseline_val rows. Standard zero-shot; greedy JSON.",
    "confirmation": "32 other dev_unseen rows, 20 negative and 12 positive, only for shortlisted edits.",
    "final": "After selection, 32 frozen baseline_test pool members, same class counts; deterministic hash order.",
    "candidate_limit": 2, "channels": 256, "scale_up_or_down": 0.04, "seed": 42,
    "gates": "On validation and confirmation: delta macro-F1 >= .02, paired stratified bootstrap "
             "95% lower bound > 0, hateful F1 and balanced accuracy drop <= .01, "
             "at most one additional false positive, no additional invalid response.",
    "controls": "Shortlist must beat a sign-shuffled, same-coordinate control; repeat must reproduce labels. "
                "Compare half-edit ablation, class and identity subgroup regressions and general capability probes.",
    "scope": "Output readout only. No acceptance as evidence of improved multimodal reasoning.",
    "stop": "Two predeclared edits maximum. If neither qualifies, freeze the original. No strength sweep.",
}


def frozen_rows(cfg, manifest, split):
    root = Path(cfg["data"]["manifest_dir"])
    entry = manifest["files"][split]
    path = root / entry["path"]
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Changed frozen file: {path}")
    rows = list(read_jsonl(path))
    if len(rows) != entry["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid split: {split}")
    return rows


def near(a, b):
    if a["group_id"] == b["group_id"] or a["image_sha256"] == b["image_sha256"]:
        return True
    if (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() <= 4:
        return True
    left, right = (" ".join(r["text"].casefold().split()) for r in (a, b))
    return bool(left and right and SequenceMatcher(None, left, right, autojunk=False).ratio() >= .92)


def holdout(pool, prior, salt):
    selected = []
    for label, count in ((0, 20), (1, 12)):
        eligible = sorted((r for r in pool if r["label"] == label),
                          key=lambda r: hashlib.sha256((salt + r["id"]).encode()).digest())
        group = []
        for r in eligible:
            if not any(near(r, p) for p in [*prior, *selected, *group]):
                group.append(r)
                if len(group) == count:
                    break
        if len(group) != count:
            raise RuntimeError("Insufficient isolated holdout examples")
        selected.extend(group)
    return sorted(selected, key=lambda r: r["id"])


def checkpoint_inventory(root, token_ids):
    import numpy as np
    from safetensors import safe_open
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    counts = Counter()
    for shard in sorted(set(index.values())):
        with safe_open(root / shard, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                item = tensors.get_slice(key)
                counts[str(item.get_dtype())] += math.prod(item.get_shape())
    with safe_open(root / index["lm_head.weight"], framework="pt", device="cpu") as tensors:
        head = tensors.get_slice("lm_head.weight")
        output_rows = np.stack([head[i:i+1].float().numpy()[0] for i in token_ids])
    return dict(counts), output_rows[1] - output_rows[0]


class Reader:
    def __init__(self, model, processor, cfg, deadline):
        self.model, self.processor, self.cfg = model, processor, cfg
        self.deadline = deadline
        self.digits = [processor.tokenizer.encode(s, add_special_tokens=False) for s in ("0", "1")]
        if any(len(ids) != 1 for ids in self.digits):
            raise ValueError("Single digit tokens required")
        self.digits = [ids[0] for ids in self.digits]
        self.counts, self.readout = checkpoint_inventory(checkpoint_location(cfg), self.digits)
        self.norm = model.model.language_model.norm
        self.calls = 0

    def measure(self, row, mode, features=False):
        import numpy as np
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Local WSP time cap reached")
        hidden, logits = [], []
        def record_hidden(module, args, output):
            hidden.append(output[0, -1].detach().clone())
        def record_logits(module, args, output):
            logits.append(output.logits[0, -1, self.digits].detach().clone())
        handles = []
        image = None
        try:
            if mode != "text_only":
                image = load_image(row, self.cfg)
            handles.append(self.model.register_forward_hook(record_logits))
            if features:
                handles.append(self.norm.register_forward_hook(record_hidden))
            result = generate(self.model, self.processor, messages(image, row["text"], input_mode=mode),
                              self.cfg, return_token_ids=True)
        finally:
            for handle in handles:
                handle.remove()
            if image is not None:
                image.close()
        self.calls += result["forward_passes"]
        ids = result.pop("token_ids")
        steps = [i for i, token in enumerate(ids) if token in self.digits]
        result.update(id=row["id"], label=row["label"], margin=None, score=None)
        contribution = None
        if result["prediction"] is not None and len(steps) == 1 and len(ids) == len(logits):
            i = steps[0]
            if self.digits[result["prediction"]] != ids[i]:
                raise ValueError("Classification token alignment failed")
            values = logits[i].float().cpu()
            result.update(margin=float(values[1] - values[0]), score=float(values.softmax(0)[1]),
                          digit_prefix=self.processor.tokenizer.decode(ids[:i]))
            if features:
                contribution = hidden[i].float().cpu().numpy() * self.readout
                if not np.isfinite(contribution).all() or abs(float(contribution.sum()) - result["margin"]) > .15:
                    raise ValueError("Checkpoint readout does not explain measured digit logit margin")
        return result, contribution


def metrics(rows):
    from statistics import mean
    from sklearn.metrics import roc_auc_score
    out = classification_metrics([r["label"] for r in rows], [r["prediction"] for r in rows])
    out.update(balanced_accuracy=out["macro_recall"], hateful_f1=out["per_class"]["1"]["f1"],
               mean_generation_seconds=mean(r["elapsed_seconds"] for r in rows))
    scored = [r for r in rows if r.get("score") is not None]
    out["score_count"] = len(scored)
    if len({r["label"] for r in scored}) == 2:
        out.update(auroc=roc_auc_score([r["label"] for r in scored], [r["score"] for r in scored]),
                   auroc_reason="Conditional digit probabilities at the generated JSON label slot; scored rows only.")
    return out


def compare(base, edit):
    import numpy as np
    if [(r["id"], r["label"]) for r in base] != [(r["id"], r["label"]) for r in edit]:
        raise ValueError("Pairing mismatch")
    old, new = metrics(base), metrics(edit)
    classes = [[i for i, r in enumerate(base) if r["label"] == y] for y in (0, 1)]
    rng = np.random.default_rng(42)
    sample = np.concatenate([rng.choice(c, (3000, len(c))) for c in classes], axis=1)
    truth = np.array([r["label"] for r in base])[sample]
    def bootstrap_f1(rows):
        pred = np.array([-1 if r["prediction"] is None else r["prediction"] for r in rows])[sample]
        return sum((2 * ((truth == y) & (pred == y)).sum(1)) /
                   ((truth == y).sum(1) + (pred == y).sum(1)) for y in (0, 1)) / 2
    low, high = np.quantile(bootstrap_f1(edit) - bootstrap_f1(base), [.025, .975]).tolist()
    delta = new["macro_f1"] - old["macro_f1"]
    changed = [b["id"] for a, b in zip(base, edit) if a["prediction"] != b["prediction"]]
    gates = {"macro_f1": delta >= .02, "bootstrap": low > 0,
             "hateful_f1": new["hateful_f1"] >= old["hateful_f1"] - .01,
             "balanced_accuracy": new["balanced_accuracy"] >= old["balanced_accuracy"] - .01,
             "false_positives": new["per_class"]["1"]["fp"] <= old["per_class"]["1"]["fp"] + 1,
             "invalid": new["invalid_count"] <= old["invalid_count"]}
    shifts = [abs(a["margin"] - b["margin"]) for a, b in zip(base, edit)
              if a.get("margin") is not None and b.get("margin") is not None]
    return {"delta_macro_f1": delta, "paired_95ci": [low, high], "changed_ids": changed,
            "mean_abs_digit_margin_change": sum(shifts)/len(shifts) if shifts else None,
            "gates": gates, "passes": all(gates.values())}


def derive(probes, contributions, *, channels=256, names=("error_readout", "visual_increment")):
    """Balanced signed readout contributions, using only original training labels."""
    import numpy as np
    directions = {}
    full = probes["image_text"]
    for name in names:
        centroids = []
        evidence = []
        for label in (0, 1):
            vectors = []
            for i, r in enumerate(full):
                v = contributions["image_text"][i]
                if r["label"] != label or v is None:
                    continue
                if name == "error_readout":
                    if r["prediction"] == label:
                        continue
                else:
                    text = contributions["text_only"][i]
                    if text is None or r.get("digit_prefix") != probes["text_only"][i].get("digit_prefix"):
                        continue
                    v = v - text
                vectors.append(v)
                evidence.append(r["id"])
            if vectors:
                centroids.append(np.mean(vectors, axis=0))
        if len(centroids) == 2:
            direction = centroids[1] - centroids[0]
            idx = np.argsort(-np.abs(direction), kind="stable")[:channels]
            directions[name] = (idx.tolist(), np.sign(direction[idx]).tolist(), evidence)
    return directions


def record_patch(run, name, reader, idx, signs, cfg):
    import torch
    weight = reader.norm.weight.detach().cpu()
    adjusted = weight.clone()
    factors = [1 + RULES["scale_up_or_down"] * sign for sign in signs]
    adjusted[idx] *= torch.tensor(factors, dtype=weight.dtype)
    changed = int((adjusted != weight).sum())
    if not changed:
        raise RuntimeError("Proposed patch has no representable changes")
    p = run / (name + ".patch.json")
    write_json(p, {"schema_version": 1, "base_model": {k: cfg["model"][k] for k in ("repo_id", "revision")},
                   "edits": [{"parameter": TENSOR, "original_sha256": tensor_sha256(weight),
                              "indices": idx, "values": factors, "operation": "scale"}],
                   "statistics": {"changed": changed, "percent_of_checkpoint": 100 * changed/sum(reader.counts.values()),
                                  "relative_tensor_l2": float((adjusted.float()-weight.float()).norm()/weight.float().norm())}})
    return p


def series(run, tag, reader, rows, mode="image_text", features=False):
    measured, vectors = [], []
    print(f"{tag}: {len(rows)} items", flush=True)
    with (run / (tag + ".jsonl")).open("x", encoding="utf-8") as stream:
        for row in rows:
            result, vector = reader.measure(row, mode, features)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            measured.append(result)
            vectors.append(vector)
    write_json(run / (tag + ".metrics.json"), metrics(measured))
    return measured, vectors


def matched_baseline(cfg, manifest_hash, val):
    base = Path(cfg["paths"]["runs_root"]) / "prompting_val" / BASE_RUN
    meta = json.loads((base / "manifest.json").read_text())
    settings = (meta["status"], meta["subset"], meta["checkpoint_identity"]["method"], meta["input_mode"],
                meta["data_manifest_sha256"], meta["inference_protocol"], meta["checkpoint_identity"]["revision"])
    if settings != ("complete", "baseline_val", "prompting", "image_text", manifest_hash,
                    inference_protocol(cfg), cfg["model"]["revision"]):
        raise ValueError("Historical baseline does not match this experiment")
    summaries = base / "results.json"
    if file_sha256(summaries) != meta["results_sha256"]:
        raise ValueError("Baseline results changed")
    entry = next(e for e in json.loads(summaries.read_text()) if e["condition"]["condition_id"] == "standard_0shot_none")
    path = base / "standard_0shot_none" / "predictions.jsonl"
    if file_sha256(path) != entry["predictions_sha256"]:
        raise ValueError("Baseline predictions changed")
    rows = list(read_jsonl(path))
    if [(r["id"], r["label"], r["image_sha256"]) for r in rows] != [
            (r["id"], r["label"], r["image_sha256"]) for r in val]:
        raise ValueError("Baseline examples changed")
    return rows


def capabilities(reader):
    from PIL import Image
    out = []
    for prompt, expected, color in [
        ("Answer with one word. What color fills the image?", "red", "red"),
        ("Answer with one word. What color fills the image?", "blue", "blue"),
        ("Answer with one digit. What is two plus three?", "5", None),
        ("Answer with one word. What is the opposite of north?", "south", None),
    ]:
        content = [{"type": "text", "text": prompt}]
        if color:
            content.insert(0, {"type": "image", "image": Image.new("RGB", (256, 256), color)})
        result = generate(reader.model, reader.processor, [{"role": "user", "content": content}], reader.cfg)
        reader.calls += result["forward_passes"]
        raw = result["raw_response"]
        out.append({"prompt": prompt, "expected": expected, "answer": raw,
                    "correct": raw.casefold().strip(" \n.!") == expected})
    return out


def subgroup_regressions(rows, base, candidate):
    groups = {}
    for row, a, b in zip(rows, base, candidate):
        tags = {tag for ref in row["source_refs"] for tag in (ref["original_annotations"].get("gold_pc") or [])}
        for tag in tags:
            group = groups.setdefault(tag, [0, 0])
            group[0] += 1
            group[1] += int(b["prediction"] == row["label"]) - int(a["prediction"] == row["label"])
    return groups


def experiment(run, cfg, history, started, widen_from=None):
    import torch
    torch.set_num_threads(4)
    root = Path(cfg["data"]["manifest_dir"])
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_hash = file_sha256(root / "manifest.json")
    if manifest["status"] != "ready" or cfg["data"]["split_protocol"] != "official":
        raise ValueError("A frozen official-split experiment is required")
    val = frozen_rows(cfg, manifest, "baseline_val")
    cached = matched_baseline(cfg, manifest_hash, val)
    train = [r for r in frozen_rows(cfg, manifest, "matched_train") if not any(near(r, v) for v in val)]
    prior_patch = None
    if widen_from:
        old = json.loads((widen_from / "history.json").read_text())
        prior_patch = json.loads((widen_from / "visual_increment.patch.json").read_text())
        if (old["status"] != "complete" or old["data_manifest_sha256"] != manifest_hash
            or old["inference_protocol"] != inference_protocol(cfg)
            or old["exploration_ids"] != [r["id"] for r in train]
            or old["rules"]["channels"] != 256 or not old["baseline_reproduced"]):
            raise ValueError("The previous 256-weight experiment must match this protocol and dataset")
        # Recover digit margins from the control that reproduced the archived baseline.
        baseline = list(read_jsonl(widen_from / "validation_original.jsonl"))
        paired = lambda rows: [(r["id"], r["label"], r["prediction"]) for r in rows]
        if paired(baseline) != paired(cached):
            raise ValueError("Archived control labels or order changed")
        history.update(previous_run=str(widen_from), previous_validation_sha256=file_sha256(widen_from / "validation_original.jsonl"))
    history.update(data_manifest_sha256=manifest_hash, exploration_ids=[r["id"] for r in train],
                   baseline_source=BASE_RUN, cached_metrics=metrics(cached), inference_protocol=inference_protocol(cfg))
    write_json(run / "history.json", history)
    model, proc = load_qwen(cfg)
    reader = Reader(model, proc, cfg, started + BUDGET_SECONDS)
    hist_path = run / "history.json"
    history.update(checkpoint_dtype_counts=reader.counts, parameters=sum(reader.counts.values()),
                   architecture=json.loads((checkpoint_location(cfg) / "config.json").read_text()),
                   gpu=torch.cuda.get_device_name(), digit_ids=reader.digits)
    write_json(hist_path, history)
    probes, contributions = {}, {}
    modes = ("image_text", "text_only") if widen_from else ("image_text", "text_only", "image_only")
    for mode in modes:
        probes[mode], contributions[mode] = series(run, "explore_" + mode, reader, train, mode, mode != "image_only")
    if widen_from:
        plans = derive(probes, contributions, channels=1024, names=("visual_increment",))
        if "visual_increment" not in plans:
            raise ValueError("The training evidence for the wider edit could not be reproduced")
    else:
        plans = derive(probes, contributions)
    patches = {}
    for name, (idx, signs, ids) in plans.items():
        patches[name] = record_patch(run, name, reader, idx, signs, cfg)
        if widen_from:
            narrow = prior_patch["edits"][0]
            wider = json.loads(patches[name].read_text())
            edit = wider["edits"][0]
            narrow_factors = dict(zip(narrow["indices"], narrow["values"], strict=True))
            prefix = dict(zip(edit["indices"][:256], edit["values"][:256], strict=True))
            if (narrow_factors != prefix or len(narrow_factors) != 256
                or prior_patch["base_model"] != wider["base_model"]
                or any(narrow[k] != edit[k] for k in ("parameter", "original_sha256", "operation"))
                or wider["statistics"]["changed"] != 1024
                or old["experiments"][name]["evidence_training_ids"] != ids):
                raise RuntimeError("Wider edit did not reproduce the 256 original edits and their evidence")
            history["original_256_edits_verified"] = True
        history["experiments"][name] = {"evidence_training_ids": ids, "patch": patches[name].name,
                                         "status": "proposed_before_validation"}
    write_json(hist_path, history)
    # Reuse the archived answers as a reproducibility check while adding digit probabilities.
    if widen_from:
        write_json(run / "validation_original.metrics.json", metrics(baseline))
    else:
        baseline, _ = series(run, "validation_original", reader, val)
        if any(a["prediction"] != b["prediction"] for a,b in zip(cached, baseline)):
            raise RuntimeError("Original baseline labels did not reproduce under the instrumented runtime")
        history["baseline_reproduced"] = True
    shortlist = []
    for name, path in patches.items():
        with apply_patch(model, path, cfg, include_final_norm=True):
            pred, _ = series(run, "validation_" + name, reader, val)
        comparison = compare(baseline, pred)
        history["experiments"][name].update(validation=comparison, tensor_restored=True,
                                              status="shortlisted" if comparison["passes"] else "rejected")
        if comparison["passes"]:
            shortlist.append((comparison["delta_macro_f1"], name))
        write_json(hist_path, history)

    # Only take the strongest validation candidate into a single independent confirmation.
    chosen = "original"
    prior = train + val
    if shortlist:
        _, name = max(shortlist)
        entry = history["experiments"][name]
        idx, signs, _ = plans[name]
        perm = list(signs)
        random.Random(42).shuffle(perm)
        random_path = record_patch(run, "random_control", reader, idx, perm, cfg)
        half_path = record_patch(run, "half_ablation", reader, idx[:len(idx)//2], signs[:len(idx)//2], cfg)
        control_results = {}
        for tag, path in (("random_control", random_path), ("half_ablation", half_path)):
            with apply_patch(model, path, cfg, include_final_norm=True):
                pred, _ = series(run, "validation_" + tag, reader, val)
            control_results[tag] = compare(baseline, pred)
        entry["controls"] = control_results
        if entry["validation"]["delta_macro_f1"] > control_results["random_control"]["delta_macro_f1"]:
            confirm = holdout(frozen_rows(cfg, manifest, "val"), prior, "confirmation-v1")
            prior += confirm
            before, _ = series(run, "confirmation_original", reader, confirm)
            gen_before = capabilities(reader)
            with apply_patch(model, patches[name], cfg, include_final_norm=True):
                after, _ = series(run, "confirmation_" + name, reader, confirm)
                again, _ = series(run, "confirmation_repeat", reader, confirm)
                gen_after = capabilities(reader)
            c = compare(before, after)
            reproducible = all(a["prediction"] == b["prediction"] for a,b in zip(after, again))
            groups = subgroup_regressions(confirm, before, after)
            general_ok = all(not a["correct"] or b["correct"] for a,b in zip(gen_before, gen_after))
            entry.update(confirmation=c, repeat_matches=reproducible, group_count_and_net_correct=groups,
                         general_capability={"base":gen_before, "candidate":gen_after})
            if c["passes"] and reproducible and general_ok and all(delta >= 0 for count,delta in groups.values() if count >= 3):
                chosen = name
        entry["status"] = "selected" if chosen == name else "rejected_at_controls_or_confirmation"
        for _, other in shortlist:
            if other != name:
                history["experiments"][other]["status"] = "not_selected_on_validation"
    history.update(selected=chosen, selection_frozen=True, forwards_before_test=reader.calls)
    write_json(run / "frozen_selection.json", {"selected":chosen, "manifest":manifest_hash,
               "patch_sha256":file_sha256(patches[chosen]) if chosen in patches else None, "rules": history["rules"]})
    write_json(hist_path, history)
    history.update(forward_passes=reader.calls, peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    if widen_from and chosen == "original":
        history.update(status="complete", final_test_accessed=False)
        return
    pool = frozen_rows(cfg, manifest, "baseline_test")
    salt = "held-out-final-v1"
    if widen_from:
        used = {r["id"] for r in read_jsonl(widen_from / "final_original.jsonl")}
        prior += [r for r in pool if r["id"] in used]
        salt = "held-out-wider-edit-v1"
    test = holdout(pool, prior, salt)
    final, _ = series(run, "final_original", reader, test)
    history["final_selected_metrics"] = metrics(final)
    if chosen != "original":
        with apply_patch(model, patches[chosen], cfg, include_final_norm=True):
            edited, _ = series(run, "final_selected", reader, test)
        history.update(final_selected_metrics=metrics(edited), final_comparison=compare(final, edited))
    history.update(status="complete", forward_passes=reader.calls,
                   peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-wsp", action="store_true", required=True)
    parser.add_argument("--widen-visual-from", type=Path, help="Test one 1,024-weight extension of a completed 256-weight run")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    cfg = load_config(HERE / "config.laptop.json")
    run = new_run(cfg, "wsp_readout")
    print(f"Run: {run}", flush=True)
    started = time.monotonic()
    history = {"status":"started", "rules":RULES, "time_cap_seconds":BUDGET_SECONDS,
               "environment":environment_metadata(), "experiments":{}, "selected":None}
    if args.widen_visual_from:
        history["rules"] = {**RULES, "channels":1024, "candidate_limit":1,
                            "scope":"Visual-increment edit only, same training evidence and scale factors, add the next 768 ranked channels.",
                            "stop":"One wider candidate. End on failed validation; same confirmation gates for a shortlist.",
                            "final":"Only if selected, evaluate on 32 fresh, screened baseline_test rows excluding the prior final sample."}
    (run / "wsp_readout.py").write_bytes(Path(__file__).read_bytes())
    write_json(run / "history.json", history)
    try:
        experiment(run, cfg, history, started, args.widen_visual_from)
    except Exception as error:
        history.update(status="incomplete", error=repr(error))
        raise
    finally:
        history["wall_seconds"] = time.monotonic() - started
        write_json(run / "history.json", history)
    print(f"Selected: {history['selected']}", flush=True)


if __name__ == "__main__":
    main()
