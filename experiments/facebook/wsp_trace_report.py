"""Summarize a completed trace experiment from its saved measurements."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .common import read_jsonl, write_json


def read(run, filename):
    return json.loads((run / filename).read_text(encoding="utf-8"))


def title(name):
    if "deepstack_merger_list" in name:
        return "DeepStack merger " + name.split(".")[-3]
    if "visual" in name:
        return "Main vision merger"
    layer, norm = re.search(r"layers\.(\d+)\.(\w+)\.weight", name).groups()
    return f"L{layer} " + ("attention input" if norm == "input_layernorm" else "MLP input")


def report(run):
    h = read(run,"history.json")
    if h["status"] != "complete":
        raise ValueError("Experiment must finish before reporting")
    ranking = read(run,"branch_trace_ranking.json")
    tensors = read(run,"tensor_interventions.json")
    ranked = sorted(tensors["results"],key=lambda e:-e["mean_abs_shift"])
    ids = np.asarray(tensors["labels"])
    rng = np.random.default_rng(42)
    sample = np.concatenate([rng.choice(np.flatnonzero(ids==y),(3000,int((ids==y).sum()))) for y in (0,1)],axis=1)
    effects = np.abs(np.asarray([e["signed_shifts"] for e in ranked]))
    resampled = effects[:,sample].mean(axis=2)
    wins = (resampled.argmax(axis=0)==0).mean()
    lo,hi = np.quantile(resampled[0],[.025,.975])
    focus = title(h["parameter"])
    traces = {m:list(read_jsonl(run / f"traces_{m}.jsonl")) for m in ("image_text","text_only")}
    a,b = traces.values()
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Trace pairing failed")
    modality_flips = sum((r["final_margin"]>0) != (s["final_margin"]>0) for r,s in zip(a,b))
    modality_fixes = sum((r["final_margin"]>0)==bool(r["label"]) and (s["final_margin"]>0)!=bool(s["label"]) for r,s in zip(a,b))
    modalities = {m:sum((r["final_margin"]>0)==bool(r["label"]) for r in data) for m,data in traces.items()}
    patch = read(run,"patches/candidate.json")
    chosen = h["candidate_groups"]
    size = len(read(run, "patches/" + ranked[0]["patch"])["edits"][0]["indices"])
    parts = np.array_split(np.arange(size), 8)
    fields = [f"{parts[e['group']][0]}–{parts[e['group']][-1]} × {e['factor']:.2f}" for e in chosen]
    gen = {tag:read(run,"validation_" + tag + ".metrics.json") for tag in ("original","candidate","control")}
    branch = ranking[0]
    k = h["candidate"]
    low_ci, high_ci = k["paired_95ci"]
    quantitative = {"most_sensitive_tensor":h["parameter"], "bootstrap_fraction_ranked_first":float(wins),
                    "mean_abs_margin_shift_95ci":[float(lo),float(hi)],"groups_in_candidate":fields,
                    "conditional_correct_by_modality":modalities, "modality_flips":modality_flips,
                    "modality_corrections":modality_fixes}
    write_json(run / "interpretation_stats.json", quantitative)
    lines = ["# Where Qwen’s meme decisions changed", "",
             f"**Selected model: {h['selected']}.** We traced 72 attention and MLP branches across 36 language layers. "
             f"Of the ten gain tensors directly perturbed, **{focus}** produced the largest mean absolute change in the final hate score.",
             "", "## Traces and causal tests", "",
             f"The 24 trace memes were balanced across the original Facebook classes. At the same JSON digit position, "
             f"adding the image to the transcription changed {modality_flips} conditional decisions, correcting {modality_fixes} "
             f"and introducing {modality_flips-modality_fixes} errors. The conditional digit decision was correct on "
             f"{modalities['image_text']}/24 image-plus-text examples and {modalities['text_only']}/24 text-only examples.",
             "", f"The largest mean absolute change in the projected margin within a branch occurred at "
             f"**{title(branch['name'])}** ({branch['mean_abs_lens_change']:.3f}). The projection applies the "
             "final language normalization and the difference of the 1 and 0 output rows to intermediate hidden states. "
             "These intermediate projections suggest where to investigate. Downstream layers can amplify or cancel them. "
             "All layer and coordinate indices are zero-based.",
             "", "Each row below is an actual intervention on a separate balanced set of 16 training memes. "
             "A single norm tensor’s gains were multiplied by 1.04. Scores are the final logit for 1 minus that for 0. "
             "Branch selection included high and low trace effects and image-sensitive branches, plus all four visual merger norms.",
             "", "| Gain tensor | Mean absolute score change | Median absolute change | Digit decisions flipped / 16 |",
             "|---|---:|---:|---:|"]
    for e in ranked:
        lines.append(f"| {title(e['name'])} | {e['mean_abs_shift']:.3f} | {e['median_abs_shift']:.3f} | {e['conditional_flips']} |")
    lines += ["", f"For {focus}, the descriptive stratified bootstrap interval for mean absolute score change is "
              f"[{lo:.3f}, {hi:.3f}]. It ranked first in {wins:.1%} of 3,000 paired resamples of the same 16 "
              "examples. Those resamples describe sensitivity to the sampled memes and do not establish a universal ranking.",
              "", "## Individual decision traces", "",
              "The examples below are the first training examples for each observed outcome when an image was "
              "added to its transcription. Positive margins favor hate. Layer columns give the image-plus-text "
              "margin projected after the full layer. The last column uses the text-only input.", "",
              "| Effect of adding image | Training ID | Label | L0 | L11 | L23 | L35 | Text only, final |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    examples = set()
    for full,txt in zip(a,b):
        truth = bool(full["label"])
        good = (full["final_margin"]>0)==truth
        good_text = (txt["final_margin"]>0)==truth
        outcome = ("corrected" if good else "introduced error") if good!=good_text else (
            "both correct" if good else "both incorrect")
        if outcome in examples:
            continue
        examples.add(outcome)
        sequence = full["before_after_attention_after_mlp"]
        values = " | ".join(f"{sequence[i][-1]:+.2f}" for i in (0,11,23,35))
        lines.append(f"| {outcome} | {full['id']} | {int(truth)} | {values} | {txt['final_margin']:+.2f} |")
    lines += ["", "## Weight edit and independent evaluation", "",
              f"On another 16 balanced training examples, we tested ±4% changes to each of eight coordinate groups of "
              f"\x60{h['parameter']}\x60. We ranked directions by mean class-balanced reduction in binary log loss. "
              f"The frozen edit changed {h['actual_changed']:,} gains ({100*h['actual_changed']/h['parameters']:.8f}% "
              f"of the checkpoint). Its zero-based coordinate ranges and multipliers were **{', '.join(fields)}**. "
              f"The relative L2 change of this tensor was {patch['relative_l2']:.4f}.",
              "", "| Coordinates (inclusive) | Mean loss reduction at ×0.96 | Mean loss reduction at ×1.04 |",
              "|---|---:|---:|"]
    groups = read(run,"group_interventions.json")["results"]
    loss = {(e["group"], e["factor"]): e["loss_gain"] for e in groups}
    for i,part in enumerate(parts):
        lines.append(f"| {part[0]}–{part[-1]} | {loss[i,.96]:+.4f} | {loss[i,1.04]:+.4f} |")
    lines += [
              "", "Validation used free generation on 32 fresh dev memes, with 20 non-hateful and 12 hateful. The random "
              "control applies the same list of multipliers to the same number of randomly chosen coordinates in the same tensor.",
              "", "| Model | Correct | Macro-F1 | Balanced accuracy | Hate precision | Hate recall | AUROC | FP | FN | Invalid |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,m in gen.items():
        c=m["confusion"]
        auc=m["auroc"]
        lines.append(f"| {key} | {c['0']['0']+c['1']['1']}/{m['count']} | {m['macro_f1']:.4f} | "
                     f"{m['balanced_accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                     f"{auc if auc is None else round(auc,4)} | {c['0']['1']} | {c['1']['0']} | {m['invalid_count']} |")
    lines += ["", f"The candidate changed {len(k['changed_ids'])} generated labels. Its macro-F1 difference was "
              f"{k['delta_macro_f1']:+.4f}, with paired stratified 95% bootstrap interval [{low_ci:+.4f}, {high_ci:+.4f}].",
              "", "## Interpretation and limits", "",
              "A large score response establishes that intervening on this tensor can move the binary decision margin under "
              "the measured conditions. An edit improves detection only when held-out predictions improve. This study identifies "
              "groups of coordinates in selected normalization tensors. It does not isolate individual neurons, identify the "
              "most important weights in the entire checkpoint, or establish improved visual reasoning. The fixed-prefix "
              "diagnostic and the freely generated validation answers measure different behaviors.",
              "", "The inclusion of image tokens changes both pixels available and sequence layout. Image–text differences "
              "alone do not distinguish those mechanisms. Ranking is conditional on a +4% intervention, local NF4 inference, "
              "this prompt and this sample. Template overlap that escaped the hash and fuzzy-text filters remains possible.",
              "", f"Run time {h['wall_seconds']/60:.1f} minutes, {h['diagnostic_forwards']} diagnostic backbone forwards, "
              f"{h['generation_forwards']} generation forwards, peak allocated CUDA memory {h['peak_gpu_allocated_gib']:.2f} GiB. "
              "All edits were restored. The run used no final-test rows.",
              "", "The original traces, tensor and group effects, frozen edit, control, predictions and gate decisions are "
              "saved beside this report. Reproduce from the project root with "
              "\x60python -m experiments.facebook.wsp_trace --execute-wsp\x60.",
              "", "The intermediate readout uses the untuned logit-lens idea, whose interpretive limitations motivate "
              "the separate perturbation tests. [Belrose et al., 2023](https://arxiv.org/abs/2303.08112)."]
    if "confirmation" in h:
        c = h["confirmation"]
        lines.extend(["", f"Independent confirmation macro-F1 difference {c['delta_macro_f1']:+.4f}; "
                      f"gates passed: {c['passes']}. See history.json for capability and reproducibility checks."])
    (run/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    plot(run,ranking,ranked,traces)


def plot(run,ranking,ranked,traces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(12,5.3),layout="constrained",width_ratios=[1.12,1])
    ax, bars = axes
    names = [(r,title(r["name"])) for r in ranking]
    for suffix,color in (("attention input","#266779"),("MLP input","#a44e31")):
        rows = sorted([(int(label.split()[0][1:]),r["mean_abs_lens_change"]) for r,label in names
                       if label.endswith(suffix)])
        x,y = zip(*rows)
        ax.plot(x,y,color=color,label=suffix.replace(" input",""),linewidth=2)
    ax.set(xlabel="Language layer (zero-based)",ylabel="Mean absolute projected margin change",
           title="Residual-stream traces · 24 memes",xlim=(0,35))
    ax.legend(frameon=False)
    bars.barh([title(r["name"]) for r in ranked[::-1]], [r["mean_abs_shift"] for r in ranked[::-1]],color="#266779")
    bars.set(xlabel="Mean absolute final margin change",title="Single-tensor perturbations · 16 other memes")
    for a in axes:
        a.spines[["right","top"]].set_visible(False)
        a.grid(alpha=.22,axis="y" if a is ax else "x")
        a.set_axisbelow(True)
    fig.savefig(run / "decision_traces.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    report(parser.parse_args().run)
