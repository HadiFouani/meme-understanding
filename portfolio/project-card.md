# Detecting hate in memes with vision-language models

Can a model recognize hate that only becomes apparent when an image and its caption are read together? I combined 11 datasets into a corpus of 200,291 records and tested Qwen3-VL on Facebook Hateful Memes. With four examples selected by text similarity, it scored **69.12% F1** for the hateful class on 200 held-out validation memes. Fine-tuning brought that to **69.64%**, with three more hateful memes detected and four more false alarms.

*Python · PyTorch · Qwen3-VL · EasyOCR · TF-IDF · QLoRA*
