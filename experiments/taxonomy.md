# Taxonomy and selective-context validation

Use the repository root, CUDA project environment and the previous balanced100
sample, cached images, predictions, and prepared_official train and val manifests.
The target is the original Facebook annotation preserved in the harmonized export.
The 100 validation examples are development data. Do not select settings on the test split.

~~~powershell
.venv\Scripts\python.exe -m model.download_smol --500m
.venv\Scripts\python.exe -m experiments.recheck_ocr
.venv\Scripts\python.exe -m experiments.taxonomy B1 old filtered
.venv\Scripts\python.exe -m experiments.selective caption
.venv\Scripts\python.exe -m experiments.selective search
.venv\Scripts\python.exe -m experiments.taxonomy B3 retrieval
.venv\Scripts\python.exe -m experiments.taxonomy C Cbase
.venv\Scripts\python.exe -m experiments.taxonomy_report
~~~

Results are under outputs/context/balanced100/taxonomy. Runs resume by image ID.
Archive the directory before changing prompts, examples or policies. The output
comparison.csv uses bare A and B names for the previous benchmark. A suffix
of -0 or -2 means taxonomy zero-shot or two-shot except Cbase-0, which uses
the earlier prompt. Two-shot supplies the same two train images with original
transcripts and labels, one per class. Only the first generated token is scored.
The original prompt already contained the project definition of identity hate.
The added taxonomy distinguishes it from mockery, abuse, toxicity, harm and aggression.

B1 uses raw EasyOCR. old uses the 256M captions with OCR. B3 uses 500M captions
with OCR. filtered drops OCR lines below 0.4. retrieval probes B3 plus Wikipedia,
reusing existing decisions for identical prompts where available. Ignore timing
for this diagnostic. C denotes selective context in this experiment, replacing
the old image-only C alias. The separate score fusion helper remains available.
C keeps raw OCR and uses 500M captions for retrieval. It includes a caption in
the final prompt when OCR has fewer than five words or a line below 0.4 confidence,
and the caption contains at least five distinct words with at most 70% overlap
with OCR. It adds up to three distinct matched Wikipedia passages. These are
heuristics, not calibrated reliability estimates. Corpus annotations are never
used to choose context for an individual validation image.

Mean and median first-token times include prompt processing and exclude model
startup, warm-up, offline enrichment and network access. The 500M B3 run was
resumed after a GPU slowdown. All saved measurements are retained. The OCR
audit compares normalized character edits with available source transcripts
only after generating the candidate OCR. It does not feed them back to Qwen.
