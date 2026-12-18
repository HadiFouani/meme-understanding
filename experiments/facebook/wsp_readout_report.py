"""Write a Markdown summary from a completed wsp_readout run without loading Qwen."""
import argparse
import json
from pathlib import Path
from .common import read_jsonl


def render_wider(run, history):
    prior = Path(history["previous_run"])
    record = history["experiments"]["visual_increment"]
    comparison = record["validation"]
    patch = json.loads((run / record["patch"]).read_text())
    stats = patch["statistics"]
    lines = ["# Qwen3-VL follow-up with 1,024 edited weights", "",
             f"Selected model **{history['selected']}**. The 1,024-weight candidate was **{record['status']}**.", "",
             "The candidate keeps all 256 previously tested visual-increment weights and their scale factors, "
             "and adds the next 768 in the same training-derived ranking. Each gain in the final language "
             "RMSNorm is multiplied by 1.04 or 0.96. The runner verified the original tensor fingerprint, "
             "the 256 matching edits, and the IDs of the training evidence before validation.", "",
             "| Validation condition | Correct / 32 | Macro-F1 | Balanced accuracy | Hate precision | Hate recall | Hate F1 | AUROC | FP | FN | Invalid |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, path in [("Original Qwen", run / "validation_original.metrics.json"),
                       ("256 edited weights", prior / "validation_visual_increment.metrics.json"),
                       ("1,024 edited weights", run / "validation_visual_increment.metrics.json")]:
        m = json.loads(path.read_text())
        c = m["confusion"]
        values = [name, f"{c['1']['1'] + c['0']['0']} / {m['count']}"] + [
            f"{m[k]:.4f}" if m[k] is not None else "—" for k in
            ("macro_f1","balanced_accuracy","precision","recall","hateful_f1","auroc")]
        values.extend(map(str, (c["0"]["1"], c["1"]["0"], m["invalid_count"])))
        lines.append("| " + " | ".join(values) + " |")
    small = list(read_jsonl(prior / "validation_visual_increment.jsonl"))
    wide = list(read_jsonl(run / "validation_visual_increment.jsonl"))
    if [(r["id"], r["label"]) for r in small] != [(r["id"], r["label"]) for r in wide]:
        raise ValueError("Narrow and wide predictions are not paired")
    switches = sum(a["prediction"] != b["prediction"] for a,b in zip(small, wide))
    lo, hi = comparison["paired_95ci"]
    lines += ["", f"Against the original model, the wider edit changed {len(comparison['changed_ids'])} "
              f"validation predictions. The macro-F1 difference was {comparison['delta_macro_f1']:+.4f} "
              f"(paired stratified 95% bootstrap interval [{lo:+.4f}, {hi:+.4f}]). "
              f"The 256- and 1,024-weight candidates disagreed on {switches} of the 32 labels.",
              "", f"Changed parameters: {stats['changed']:,}, or {stats['percent_of_checkpoint']:.8f}% of "
              f"the checkpoint. Relative L2 change of the final norm: {stats['relative_tensor_l2']:.4f}. "
              f"Mean absolute digit-margin change from the original: {comparison['mean_abs_digit_margin_change']:.4f}.",
              "", "These are paired zero-shot validation results on the fixed Facebook sample. "
              "The original baseline was reused after verifying its labels, images, split and inference protocol."]
    if history.get("final_test_accessed") is False:
        lines += ["", "The original model was retained and this follow-up used no final-test examples."]
    else:
        final = history["final_selected_metrics"]
        lines += ["", f"On {final['count']} fresh final-test items, the selected model had accuracy "
                  f"{final['accuracy']:.4f} and macro-F1 {final['macro_f1']:.4f}."]
    lines += ["", f"The run took {history['wall_seconds']/60:.1f} minutes on the laptop. See "
              "\x60history.json\x60 for the rules and decisions, \x60validation_visual_increment.jsonl\x60 "
              "for individual responses and \x60visual_increment.patch.json\x60 for the reproducible delta.",
              "", "From the project root, reproduce with", "",
              "\x60\x60\x60bash",
              f'python -m experiments.facebook.wsp_readout --execute-wsp --widen-visual-from "{prior.as_posix()}"',
              "\x60\x60\x60"]
    return "\n".join(lines) + "\n"


def render(run):
    h = json.loads((run / "history.json").read_text(encoding="utf-8"))
    if h["status"] != "complete":
        raise ValueError("The run must finish before summarizing it")
    if h.get("previous_run"):
        return render_wider(run, h)
    lines = ["# Qwen3-VL weight-edit pilot", "",
             f"Selected model **{h['selected']}**. This run used the original Facebook binary labels, "
             "the standard zero-shot prompt, greedy decoding and NF4 inference with FP16 computation.", "",
             "## Results", "",
             "| Evaluation | N | Accuracy | Balanced accuracy | Macro-F1 | Hate precision | Hate recall | Hate F1 | AUROC | TN / FP / FN / TP | Invalid | Seconds per answer |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for prefix in ("explore_", "validation_", "confirmation_", "final_"):
        for path in sorted(run.glob(prefix + "*.metrics.json")):
            m = json.loads(path.read_text())
            c = m["confusion"]
            matrix = [c["0"]["0"], c["0"]["1"], c["1"]["0"], c["1"]["1"]]
            name = path.name.removesuffix(".metrics.json")
            values = [name, str(m["count"])] + [
                f"{m[k]:.4f}" if m[k] is not None else "—"
                for k in ("accuracy","balanced_accuracy","macro_f1","precision","recall","hateful_f1","auroc")]
            values += [" / ".join(map(str, matrix)), str(m["invalid_count"]), f"{m['mean_generation_seconds']:.2f}"]
            lines.append("| " + " | ".join(values) + " |")
    lines += ["", "AUROC uses the model's conditional probability of the digit 1 among the two label digits at its generated JSON label position. It measures ranking. The classifications in the table come from free generation.", "",
              "## Interventions", "",
              "Both edits adjust 256 gains in the 4,096-dimensional final language RMSNorm. At the digit position, the contribution of channel j to the class margin is its normalized activation times the difference between the two digit output weights. The script checks that these contributions reconstruct the observed logit margin within 0.15. For each intervention it ranks channels by the absolute difference of class means and scales their original gains by 1.04 or 0.96 according to the sign.", "",
              "- **error_readout** uses misclassified training examples from both classes. It tests whether small readout corrections can separate false positives and false negatives.",
              "- **visual_increment** uses the paired difference between image-plus-text and text-only contributions on training examples with matching digit prefixes. It tests whether Qwen underweights evidence introduced by the image.", ""]
    for name, e in h["experiments"].items():
        d = e["validation"]
        p = json.loads((run / e["patch"]).read_text())["statistics"]
        fails = ", ".join(k for k,v in d["gates"].items() if not v) or "none"
        lines += [f"**{name}** — {e['status']}. {p['changed']} parameters changed "
                  f"({p['percent_of_checkpoint']:.8f}% of the checkpoint). Relative L2 change of the targeted tensor "
                  f"was {p['relative_tensor_l2']:.4f}. {len(d['changed_ids'])} validation labels changed. "
                  f"Macro-F1 difference {d['delta_macro_f1']:+.4f}, paired 95% bootstrap interval "
                  f"[{d['paired_95ci'][0]:+.4f}, {d['paired_95ci'][1]:+.4f}]. "
                  f"Mean absolute digit-margin shift {d['mean_abs_digit_margin_change']:.4f}. "
                  f"Failed gates: {fails}. Delta file: \x60{e['patch']}\x60.", ""]
    modes = {mode: list(read_jsonl(run / f"explore_{mode}.jsonl"))
             for mode in ("image_text", "image_only", "text_only")}
    lines += ["## Training-example diagnostics", "",
              "Image only includes any lettering still visible in the image. Text only uses the dataset transcription. Modal differences can establish that the input affects a decision. They cannot identify a specific attention head or prove correct visual reasoning.", "",
              "| Example | Source label | Image + text | Image only | Text only |",
              "|---|---:|---:|---:|---:|"]
    for a,b,c in zip(modes["image_text"], modes["image_only"], modes["text_only"]):
        lines.append(f"| {a['id']} | {a['label']} | {a['prediction']} | {b['prediction']} | {c['prediction']} |")
    for other in ("text_only", "image_only"):
        pairs = list(zip(modes[other], modes["image_text"]))
        fixes = [a["id"] for a,b in pairs if a["prediction"] != a["label"] and b["prediction"] == a["label"]]
        regressions = [a["id"] for a,b in pairs if a["prediction"] == a["label"] and b["prediction"] != a["label"]]
        lines += ["", f"Switching from {other} to image plus text corrected {len(fixes)} "
                  f"({', '.join(fixes) or 'none'}) and introduced {len(regressions)} errors "
                  f"({', '.join(regressions) or 'none'})."]
    by_id = {r["id"]: r for r in modes["image_text"]}
    reviewed = [
        ("fhm_08593", 1, 0, "The neutral caption “18 years later” links a horse scene to a person wearing a horse mask. The source fine-grained annotation records racial dehumanization. Qwen returned 0. The implied comparison depends on the images, and this observation cannot determine whether the model missed the comparison or interpreted its target differently."),
        ("fhm_40839", 0, 1, "A four-panel photo and a reference to the film White Chicks prompt the viewer to identify people. The fine-grained source records no protected target and no attack. Qwen returned 1. Missing the film reference is a plausible explanation, but the binary output cannot establish why Qwen made that call."),
        ("fhm_17860", 0, 0, "A cat appears alongside a physical threat. The source records no protected target and no identity attack. Qwen correctly returned 0 on this example."),
    ]
    for ident, truth, pred, note in reviewed:
        if ident in by_id and (by_id[ident]["label"], by_id[ident]["prediction"]) == (truth,pred):
            lines.extend(["", f"**{ident}**. {note}"])
    if all(e["status"]=="rejected" for e in h["experiments"].values()):
        lines += ["", "Every evaluated intervention failed validation. The prespecified rule reserved independent confirmation, matched random perturbations, half-edit ablation and general capability tests for a shortlisted edit. The final held-out result measures the original model. The rejected deltas remain available for reproduction."]
    lines += ["", "## Scope and reproducibility", "",
              f"- Pinned revision \x60{h['architecture']['architectures'][0]}\x60, "
              f"\x60{json.loads((run/'config.json').read_text())['model']['revision']}\x60. "
              f"The checkpoint contains {h['parameters']:,} parameters. Source tensor counts by type: {h['checkpoint_dtype_counts']}.",
              "- The vision encoder has 27 blocks and merges 2×2 spatial patches into language-width vectors. Features from vision blocks 8, 16 and 24 also enter early language blocks. The decoder has 36 layers. This experiment changed only the final language norm. Classification behavior alone cannot establish improved target recognition, sarcasm interpretation or visual grounding.",
              "- Official train / dev_unseen / test_unseen partitions contain 8,500 / 540 / 2,000 examples. This pilot used a fixed 32-row validation sample and a 32-row stratified final sample. Exact pixel hashes, dHash distance ≤4 and normalized text similarity ≥0.92 screen for overlap with earlier examples. Unknown template families may still overlap. Final example selection began after recording the model choice.",
              "- The original zero-shot predictions were verified against their stored hashes and reproduced on all validation IDs. Bootstrap intervals use 3,000 paired, class-stratified resamples. The small samples limit what can be inferred about fairness, rare phenomena and other datasets.",
              "- The edit fraction describes what this pilot tested. The minimum edit size required for improvement and the relative importance of the vision encoder, merger, attention heads and decoder layers remain open. A modality change can expose dependence on the pixels without proving which mechanism produced the decision.",
              f"- Local compute used {h['wall_seconds']/60:.1f} minutes, {h['forward_passes']} Qwen forward calls and {h['peak_gpu_allocated_gib']:.2f} GiB of peak allocated CUDA memory. No hosted model was called by the script.",
              "- Reproduce from the project root with \x60python -m experiments.facebook.wsp_readout --execute-wsp\x60. A fresh run directory receives the rules, environment, source snapshot, predictions, scores, deltas, gate decisions and frozen model selection.",
              "- Methodological reference: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run
    path = folder / "report.md"
    path.write_text(render(folder), encoding="utf-8")
    print(path)
