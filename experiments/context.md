# Architecture B on harmonized memes

Run from the repository root with the project's CUDA environment and mounted
paths from model/settings.json. The classifier uses the existing pinned 4-bit
Qwen3-VL-8B-Instruct. The first preparation downloads English EasyOCR weights
and SmolVLM-256M-Instruct. Images stay local.

On unreliable connections run `.venv\Scripts\python.exe -m model.download_smol`
first. This uses requests and the Hugging Face Hub client, saves 4 MiB ranges
under model/local_cache, resumes partial ranges, and checks the final SHA-256.

Evaluation defaults to --response fast, which requests a binary digit followed
by a short reason. Use --response label for just the digit or --response json
for the original verbose JSON instruction. Compare A and B using the same mode.
Fast and label records contain first-token and full inference times in seconds.
The first token is the decision only when the model follows the digit format.
Timings exclude indexing, image decoding, retrieval, and weight loading.

After Wikipedia preparation, run the five-way comparison with

~~~powershell
.venv\Scripts\python.exe -m experiments.context evaluate --wikipedia --limit 3 --laptop --response fast --ablate
~~~

A uses the image alone. B1 adds OCR, B2 adds a caption, B3 adds both,
and B4 also includes retrieved passages. B3 and B4 have identical inputs
on retrieval misses. One warm-up is excluded. Arm order rotates by two
positions per image. Each configuration runs once per image.

~~~powershell
.venv\Scripts\python.exe -m pip install easyocr==1.7.2
.venv\Scripts\python.exe -m unittest experiments.test_context model.test_preparation
.venv\Scripts\python.exe -m experiments.context check --limit 2
.venv\Scripts\python.exe -m experiments.context prepare --limit 2
.venv\Scripts\python.exe -m experiments.context evaluate --limit 2
~~~

For a larger comparison run both commands with the same selection.

~~~powershell
.venv\Scripts\python.exe -m experiments.context prepare --datasets FHM_FHM-FG MAMI --split val --limit 100
.venv\Scripts\python.exe -m experiments.context evaluate --datasets FHM_FHM-FG MAMI --split val --limit 100
~~~

Selection shuffles the pooled eligible rows with the settings seed. Use
--limit 0 for all eligible examples. Only source-mapped Boolean identity_hate
labels qualify. Check class support before interpreting macro F1. Reserve test
for the final comparison. Use prepare --split train for future training context.
Training is disabled. A future collator can call cached(image, directory)
and context(data, knowledge) before passing context to make_messages for B.

Inspect outputs/context/cache for OCR in detector order, boxes, confidence and
captions. Rerunning prepare reuses completed images. The caption check rejects
common verdict phrases but cannot guarantee neutrality. Inspect descriptions
before a large run. English OCR can miss stylized or multilingual text.

For live retrieval on the laptop, run

~~~powershell
.venv\Scripts\python.exe -m experiments.context prepare --wikipedia --limit 3
.venv\Scripts\python.exe -m experiments.context evaluate --wikipedia --laptop --limit 3
~~~

Preparation sends up to three candidate titles per image to English Wikipedia.
Candidates come from a reference dictionary and capitalized names found in
OCR and captions. This can miss obscure references and OCR errors. The cache
in outputs/context/wikipedia records the query, article URL, revision and
short introduction or a miss. Network errors interrupt preparation so it
can be resumed. Evaluation reads the cache offline. Omit --wikipedia during
evaluation to compare the same captions and OCR without Wikipedia evidence.

Local retrieval takes --knowledge passages.json on evaluate. Supply a
reviewed JSON array of independent facts with sources, for example

~~~json
[{"keywords":["Eiffel Tower"],"passage":"The Eiffel Tower is in Paris, France.","source":"https://www.toureiffel.paris/en"}]
~~~

Use only independent reference material, excluding annotations and verdicts.
Up to three passages are ranked by distinct matching phrases in OCR and
caption. Inspect predictions.jsonl for actual hits, raw answers, parsed labels
and explanations. Each evaluation creates a dated directory in outputs/context.
metrics.json reports both arms and B minus A. Invalid labels count as errors.
Explanation quality requires manual review.

On the low-memory configuration, use the verified SSD checkpoint and CPU output head
with --laptop. To reproduce the three-example pilot using an independent
8B description pass, run

~~~powershell
.venv\Scripts\python.exe -m experiments.context prepare --laptop --caption-8b --limit 3
.venv\Scripts\python.exe -m experiments.context evaluate --laptop --caption-8b --limit 3
~~~

Omit --caption-8b from both commands for the default 256M captioner.
Finish preparation before starting another EasyOCR process because its
initial downloads share a temporary archive. A numerical overflow during
beam search triggers greedy OCR for that image. Cache entries record the
decoder. For one-class samples, macro scores are omitted and accuracy is
the recall of the observed class. Invalid JSON counts as an error.
