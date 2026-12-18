# Phase 2 B1 validation protocol

From the repository root with the project environment, frozen balanced100
Phase 1 results, prepared_official manifests and mounted original train data:

~~~powershell
.venv\Scripts\python.exe -m experiments.phase2 prepare
.venv\Scripts\python.exe -m experiments.phase2 run
.venv\Scripts\python.exe -m experiments.phase2_report
~~~

Results and the exact demonstration sets are in outputs/context/balanced100/phase2.
The run resumes by example, selector and shot count. Archive the directory before
changing any settings. The report uses audit.json for post-hoc transcript comparisons.
It contains normalized character error rates and source text by validation ID.

The validation query is the Phase 1 B1 image, raw EasyOCR and original prompt.
Training examples use images, source transcripts and binary labels in the previous
two-shot chat format, alternating 0 then 1. Sampling seeds affect selection only.
Random pools use one fixed nested set per seed. Similarity uses TF-IDF cosine over
word-boundary character 3–5 grams, fitted only on training transcripts and queried
with validation OCR. Each class contributes half the shots, with distinct image
groups. Official validation groups and matching validation pixel hashes are excluded.
The report's overlap analysis uses normalized source text after inference only.

The primary cutoff is 0.50. The 0.60 sensitivity analysis uses the Phase 1
development candidate. Times include prompt processing and one forward pass after
warm-up, excluding retrieval, decoding images from disk and model initialization.
Rows named phase1 reuse the previous measured baseline. Outcomes use original FHM
labels. This repeatedly used validation set cannot establish held-out performance.
