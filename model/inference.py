"""Baseline/enriched generation using an already loaded native HF VLM."""
from .architectures import make_messages, parse_prediction
from time import perf_counter
import re


def fast_predict(model, processor, image, *, architecture, context, label_only=False, decision_only=False,
                 taxonomy="", examples=()):
    """Time the first decision token separately from the optional rationale."""
    import torch
    started = perf_counter()
    instruction = "Reply with 1 for hateful or 0 for non-hateful as the first token."
    if not label_only:
        instruction += " Then give one reason in at most 12 words."
    messages = make_messages(image, architecture=architecture, context=context, response_format=instruction)
    if taxonomy:
        messages[0]["content"][1]["text"] = taxonomy + "\n" + messages[0]["content"][1]["text"]
    messages = [*examples, *messages]
    inputs = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
        return_tensors="pt", add_generation_prompt=True).to(model.device)
    prepared = perf_counter()

    class FirstToken:
        calls = 0
        at = None

        def put(self, ids):
            self.calls += 1
            if self.calls == 2:  # generate sends the prompt first
                self.at = perf_counter()
                print(architecture, "first token", ids.item(), round(self.at-started, 3), flush=True)

        def end(self):
            pass

    timer = FirstToken()
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, use_cache=True, logits_to_keep=1,
                                max_new_tokens=1 if label_only or decision_only else 40, streamer=timer)
    generated = tokens[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    match = re.fullmatch(r"([01])\b[\s:.,-]*(.*)", raw, re.S)
    prediction = None
    if match:
        prediction = dict(label="hateful" if match[1] == "1" else "non-hateful", explanation=match[2])
    return dict(prediction=prediction, raw_response=raw, architecture=architecture,
                input_seconds=prepared-started, first_token_seconds=timer.at-started,
                elapsed_seconds=perf_counter()-started, generated_tokens=generated.shape[1])


def predict(model, processor, image, *, architecture="A", context=None, explain=True, max_new_tokens=160):
    import torch
    if architecture not in ("A", "B", "C"):
        raise ValueError("Use A, B or C for single-model classification")
    messages = make_messages(image, architecture=architecture, context=context, explain=explain)
    inputs = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
        return_tensors="pt", add_generation_prompt=True)
    inputs = inputs.to(model.device)
    model.eval()
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    generated = tokens[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(generated, skip_special_tokens=True)[0]
    return {"prediction": parse_prediction(text), "raw_response": text,
            "probability": None, "architecture": architecture}
