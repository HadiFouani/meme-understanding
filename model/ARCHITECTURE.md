# Architecture and training plan

Source: `Meme_detection.pdf`, pages 1-11.
The PDF is a research specification, not a script to execute. No training has started.

## Checkpoints

| Key | Publisher checkpoint | Structure / handling |
|---|---|---|
| `qwen3_vl_8b` | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | ViT visual processing with merger/DeepStack connections into the autoregressive LM; initial candidate. |
| `internvl3_5_8b` | [InternVL3.5-8B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF) | Vision tower, MLP projector, Qwen3 LM; use the HF-native checkpoint, not the custom-format version. |
| `gemma4_12b` | [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it) | The linked checkpoint is `gemma4_unified`: encoder-free visual patch embedding plus LM, not a separate conventional ViT. Freeze/adapt `embed_vision` for its visual component. |
| `phi4_multimodal` | [Phi-4 multimodal](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) | Custom image/audio embedding and modality adapters around a causal LM. Loader is explicit opt-in; its legacy publisher stack needs separate validation. |
| `llava_next_7b` | [LLaVA-NeXT Mistral 7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf) | CLIP vision tower, multimodal projector, Mistral LM. This is the PDF's checkpoint, not the old OneVision implementation. |

Pinned commits and downloaded small configs are recorded in `registry.py` and
`metadata/hub_verification.json`. These checks do not download pretrained weights.

## A-D input and fusion architectures

```mermaid
flowchart LR
  I[Meme image] --> A[A: VLM + classification prompt]
  I --> X[Separate OCR / neutral caption / optional retrieval]
  I --> B[B: VLM + image + enriched context]
  X --> B
  I --> M1[VLM 1]
  I --> M2[VLM 2]
  M1 --> C[C: calibrated score fusion]
  M2 --> C
  B --> D[D: two enriched VLMs + calibrated fusion]
```

- A: original image and the project identity-hate definition; no enrichment.
- B: original image plus separately generated OCR, neutral visual description and optional retrieved evidence.
- C: two independently evaluated models; calibrate probabilities and fit fusion weight/threshold on validation only. No simultaneous GPU residency is required.
- D: B applied to each model, then C; test after B and C show independent benefits.

`architectures.py` defines A/B inputs and C/D score fusion. Context generation,
retrieval indexing and calibration fitting are extension points, not fabricated
results. Do not use dataset rationales or label-revealing descriptions as input
enrichment. No VLM self-reported confidence is treated as a calibrated probability.
Strictly parse outputs and retain invalid responses as invalid.

## Training methods

Start from the publishers' pretrained weights. The document proposes task SFT,
not training a foundation model from scratch. Zero-shot, few-shot and concise
evidence prompting do not update weights; evaluate these before SFT.

| Strategy | Trainable components |
|---|---|
| `full` | All model parameters; requires unquantized weights and substantial hardware. |
| `frozen_vision` | LM, output head and connector; visual backbone stays frozen. For Gemma's encoder-free input stack, the visual embedder is the connector. |
| `lora_lm` | LM LoRA adapters only; original LM, visual component and connector frozen. Initial strategy. |
| `lora_vision_language` | LoRA on visual and LM layers; connector frozen. Exact target modules are checked before adaptation. |

4-bit NF4 loading plus LoRA is an optional memory-saving implementation of LoRA,
not a guarantee that an 8B/12B VLM fits 6 GB VRAM. Full/frozen-vision training of
quantized base weights is rejected. Phi-4's shipped adapters are not modified by
the generic strategy helper; use a validated dedicated recipe first.

`sft.py` prepares response-only autoregressive cross-entropy: prompt, image and
padding tokens are masked. Microbatch size is 1 with accumulation; examples that
exceed the token budget raise an error rather than truncating image tokens.
Initial checkpoint selection uses validation loss. Final classification
assessment should include accuracy, precision/recall, macro-F1, confusion matrix,
AUROC for actual continuous scores and calibration. Explanation evaluation is
separate; label-only SFT does not invent explanation targets.

## Data and leakage

Read the harmonised JSONL lazily and retain original image/archive locators.
Default target is `labels.identity_hate`; nulls are excluded from that task's loss.
Only `source_mapping` field provenance is included by default; inclusion of AI
annotations must be explicit. Do not equate misogyny/harm/offense negatives with
global non-hate. Training is blocked if eligible partitions lack either class.

Use explicit train/val/test partitions. Unassigned and conflicting partitions are
not included. Canonical IDs remove repeated records; repeated image groups and
train/val group overlap block training. Existing image groups do not establish
that all fresh-pixel and near-duplicate leakage has been resolved. Complete that
audit before drawing final study conclusions. Test labels must never influence
few-shot selection, retrieval, caption generation, calibration or tuning.

## Retrieval research extensions

[RGCL and RA-HMD](https://github.com/JingbiaoMei/RGCL) are research frameworks,
not additional Hugging Face VLM checkpoints. The PDF reserves them for E7:
retrieval-guided contrastive learning, or SFT followed by contrastive adaptation.
Their reproduction code and retrieval training are not implemented or run here.
Build retrieval indices on training data only and exclude evaluation duplicate
groups. The registry preserves the official link for later integration.

## Storage

`data/WEIGHTS/`

```text
base_models/<model>/<pinned_revision>/
runs/<model>/<dataset_or_dataset_mix>/<strategy>/<UTC_run_id>/
    manifest.json
    checkpoints/checkpoint-*/
    adapter/          # final PEFT weights, without duplicating the base
    full_model/       # alternative for full fine-tuning
    processor/
```

Each run is unique. Store dataset names, task, base revision, settings and counts
in its manifest. `storage.save_checkpoint` saves adapters for PEFT models and full
weights otherwise. Call it after training with the returned best model; no save
or training is triggered automatically by package import. Trainer checkpoints
also retain optimizer/scheduler state for resume and may be much larger than
final adapters. Keep only two epoch checkpoints per run by default.

Download one base checkpoint at a time; quantizing at load time still downloads
the original full checkpoint. Shared base weights avoid copies for every dataset.
Drive filesystem free space does not establish your Google account quota. For
GPU training on another host, stage needed files on its local SSD and copy final
artifacts back; Drive streaming may be slow for repeated image/ZIP reads.
