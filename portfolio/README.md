# Detecting hate in memes with vision-language models

*Multimodal machine learning · Data engineering · Information retrieval · Model evaluation*

I built a pipeline that brings together **200,291 records from 11 datasets** and used it to study how a vision-language model interprets memes. On Facebook Hateful Memes, I found that choosing relevant examples for the prompt made a substantial difference during development. Once the model had those examples, fine-tuning offered little measurable benefit on held-out data.

## Why memes are hard to classify

A photo of an animal can be harmless. So can a sentence about someone's nationality. Put them together and the meme can imply a dehumanizing comparison. To recognize the attack, a model has to read the words, identify what the image depicts and infer who the comparison targets.

I wanted to know which clues helped the model make that connection. Would it benefit most from a transcript, a description of the scene, background knowledge or examples of similar memes?

## Building a shared dataset

The sources covered different tasks, including hate speech, misogyny, offensiveness and harmful content. One challenge was deciding when two labels meant the same thing. For example, a dataset might mark a joke as offensive without saying whether it targets an identity group. In that case, I left the hate label unknown. Treating it as a negative would have taught the model something the annotators never said.

I wrote 11 data adapters to convert the source files into a common JSONL format. I linked overlapping records while preserving the original labels, text, image references and dataset splits. The pipeline consolidated **205,996 source records into 200,291 entries** and retained **245,663 references to original annotations**. The corpus includes social media posts as well as memes.

For the classification experiments, I used **Facebook Hateful Memes** and its original binary labels. This gave me a consistent definition of the task. I drew examples from 8,500 training memes and split my evaluation into two balanced samples from the validation partition. I used 100 memes for development and reserved 200 others for the final comparison. The official test set remained untouched.

## What I built and tested

I kept **Qwen3-VL-8B-Instruct** as the classifier and always gave it the original image. I changed the information it received alongside the image.

- **Reading the text.** I used EasyOCR to transcribe the words printed on each meme. On the development sample, this raised the number of hateful memes detected from 15 to 22 out of 50.
- **Adding context.** I tested scene descriptions from SmolVLM and short Wikipedia passages. Neither improved on the image and transcript together in the initial comparison.
- **Choosing examples.** I ranked training transcripts by similarity to the detected text using character-level TF-IDF and cosine similarity. For each query, I showed Qwen two hateful and two non-hateful examples, each with its image, transcript and label. I also compared random selection and visual retrieval with SigLIP2.
- **Parameter-efficient fine-tuning.** I used 4-bit QLoRA to train 212,992 adapter parameters in the last four language layers while keeping the base model and vision encoder frozen. The run covered 5,836 distinct training memes in about 4 hours and 45 minutes.

## Which examples helped?

![Development results for hateful-class F1. The image alone scored 42.25%, adding OCR scored 53.66%, adding four random examples averaged 55.19%, and adding four text-matched examples scored 70.71%.](retrieval-results.svg)

With the same number of examples and the same class balance, text matching outperformed random selection by **15.52 F1 points** on the development sample. Four matched examples also tied eight on accuracy at 71%, while reducing average model decision time from 2.27 to 1.63 seconds per meme. Those timings exclude preprocessing and retrieval.

## Was fine-tuning worth it?

I chose a decision threshold for each configuration on the 100 development memes, then froze it before evaluating the other 200. The holdout contained 100 hateful and 100 non-hateful memes. Both four-example configurations received the same examples for each query.

| Model with image and OCR | Threshold | Accuracy | Precision | Recall | Hateful-class F1 |
|---|---:|---:|---:|---:|---:|
| Qwen + four matched examples | 0.01 | **66.5%** | 64.1% | 75% | 69.12% |
| QLoRA without examples | 0.09 | 57.5% | 54.4% | **92%** | 68.40% |
| QLoRA + four matched examples | 0.18 | 66.0% | 62.9% | 78% | **69.64%** |

At their selected thresholds, the fine-tuned model with four examples detected **78** hateful memes compared with **75** for the base model. It also incorrectly flagged **46** non-hateful memes compared with **42**. At the same 0.50 threshold, both models detected 61 hateful memes and raised 30 false alarms.

The fine-tuned model's 0.52-point F1 lead had a 95% paired bootstrap confidence interval of **−1.63 to +3.06 points**. With that uncertainty and the additional training cost, I would keep the base model with four retrieved examples as my reference system.

## What I would test next

I excluded matching image hashes and known training groups from the holdout, but similar templates and wording can still recur. I would test on unseen meme templates and on data with a more realistic mix of classes. I would also focus on non-hateful memes that mention identity groups, since false alarms were a major weakness of the best-scoring configuration.

**Tools** · Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, scikit-learn, EasyOCR and SQLite
