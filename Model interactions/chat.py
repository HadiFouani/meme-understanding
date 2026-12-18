"""Local multimodal chat: actual image uploads, conversation, examples and traces.

Run from the repository root:
    python "Model interactions/chat.py"

No training, automatic downloads, or chat files. Only localhost is served.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import queue
import secrets
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from model.registry import MODELS
from model.storage import settings

DEFAULT_SYSTEM = "You are a helpful multimodal assistant. Answer using the provided images and text. Describe only visible details, and state uncertainty when needed."
MAX_IMAGES = 6
MAX_INPUT_TOKENS = 2048


def decode_images(items):
    """Decode actual uploaded bytes into PIL images, never send filenames as images."""
    from PIL import Image, ImageOps
    if not isinstance(items, list) or len(items) > MAX_IMAGES:
        raise ValueError(f"Attach at most {MAX_IMAGES} images per request")
    images = []
    for item in items:
        data_url = item.get("data", "")
        if not data_url.startswith("data:image/") or ";base64," not in data_url:
            raise ValueError("An attachment must contain image bytes, not a path or URL")
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        if len(raw) > 10 * 1024 * 1024:
            raise ValueError("Each image must be at most 10 MB")
        with Image.open(io.BytesIO(raw)) as original:
            if original.width * original.height > 20_000_000:
                raise ValueError("Image exceeds 20 million pixels")
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.load()
        images.append(image)
    return images


def user_message(prompt, images):
    if not prompt.strip() and not images:
        raise ValueError("Write a prompt or attach an image")
    content = [{"type": "image", "image": image} for image in images]
    if prompt.strip():
        content.append({"type": "text", "text": prompt.strip()})
    return {"role": "user", "content": content}


def input_summary(messages):
    """Readable trace without base64 blobs; image objects remain in real messages."""
    result = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [({"type": "image", "decoded_pixels": True,
                         "width": part["image"].width, "height": part["image"].height}
                        if part["type"] == "image" else part) for part in content]
        result.append({"role": message["role"], "content": content})
    return result


class Chat:
    def __init__(self):
        self.config = settings()
        self.history = []
        self.name = None
        self.context_model = None
        self.model = self.processor = self.torch = None
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def checkpoint_path(self, name):
        """Prefer the verified SSD copy over tensor reads on virtual Drive."""
        spec = MODELS[name]
        source = Path(self.config["weights_root"]) / "base_models" / name / spec.revision
        cache = ROOT / "model" / "local_cache" / name / spec.revision
        if name == "qwen3_vl_8b" and cache.exists():
            from experiments.facebook.checkpoint_cache import checkpoint_location
            return checkpoint_location({"model": {
                "repo_id": spec.repo_id, "revision": spec.revision,
                "base_dir": str(source), "local_cache_dir": str(cache),
            }})
        return source

    def catalog(self):
        result = []
        for name, spec in MODELS.items():
            installed, reason = False, "Not downloaded"
            try:
                path = self.checkpoint_path(name)
                if (path / "config.json").is_file():
                    index = path / "model.safetensors.index.json"
                    files = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()) if index.is_file() else {"model.safetensors"}
                    installed = all((path / f).is_file() for f in files)
                    reason = "Downloaded" if installed else "Incomplete weights"
                if spec.custom_code:
                    installed, reason = False, "Requires separate publisher-code environment"
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                reason = f"Unavailable: {error}"
            result.append({"key": name, "title": spec.repo_id, "available": installed,
                           "status": reason, "loaded": self.name == name})
        return result

    def unload(self):
        self.model = self.processor = None
        self.name = None
        self.history.clear()
        self.context_model = None
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def load(self, name, emit):
        if name == self.name and self.model is not None:
            emit("trace", message="Reusing the loaded model; no reload needed.")
            return
        options = {x["key"]: x for x in self.catalog()}
        if name not in options or not options[name]["available"]:
            raise ValueError(options.get(name, {}).get("status", "Unknown model"))
        preserve = self.name is None and self.context_model in (None, name)
        saved_history = self.history.copy() if preserve else []
        self.unload()
        self.history = saved_history
        self.context_model = name
        if not preserve:
            emit("reset", message="Model changed; conversation cleared.")
        emit("trace", message="Importing the existing CUDA/Transformers libraries…")
        import torch
        import transformers
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. This setup uses 4-bit GPU inference.")
        torch.set_num_threads(6)
        spec = MODELS[name]
        path = self.checkpoint_path(name)
        cpu_head = torch.cuda.get_device_properties(0).total_memory < 10 * 2**30
        device_map = {"model": 0, "lm_head": "cpu"} if cpu_head else {"": 0}
        emit("trace", message=f"Loading {spec.repo_id} locally in 4-bit NF4. This can take a few minutes.",
             checkpoint=str(path), device_map=device_map, revision=spec.revision, downloads=False)
        tick = time.monotonic()
        processor = transformers.AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        if name == "qwen3_vl_8b":
            processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 147456}
        quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
            llm_int8_enable_fp32_cpu_offload=cpu_head)
        model = getattr(transformers, spec.class_name).from_pretrained(str(path),
            local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            quantization_config=quant, device_map=device_map, attn_implementation="sdpa", low_cpu_mem_usage=True)
        model.eval()
        self.model, self.processor, self.name = model, processor, name
        emit("trace", message="Model loaded and kept in memory for follow-up prompts.",
             seconds=round(time.monotonic() - tick, 2), gpu_gib=round(torch.cuda.memory_allocated() / 2**30, 2))

    def messages(self, payload, current):
        messages = [{"role": "system", "content": str(payload.get("system", DEFAULT_SYSTEM))}] + self.history + [current]
        image_count = sum(part.get("type") == "image" for m in messages
                          if isinstance(m["content"], list) for part in m["content"])
        if image_count > MAX_IMAGES:
            raise ValueError(f"Conversation contains more than {MAX_IMAGES} images. Start a new chat.")
        return messages

    def generate(self, payload, emit):
        self.load(payload["model"], emit)
        images = decode_images(payload.get("images", []))
        current = user_message(str(payload.get("prompt", "")), images)
        messages = self.messages(payload, current)
        emit("trace", message=f"Decoded {len(images)} new image(s) into RGB pixels; original files are unchanged.")
        emit("inputs", messages=input_summary(messages))
        inputs = self.processor.apply_chat_template(messages, tokenize=True,
            return_dict=True, return_tensors="pt", add_generation_prompt=True)
        n = inputs["input_ids"].shape[1]
        max_new = int(payload.get("max_new_tokens", 128))
        if not 1 <= max_new <= 512:
            raise ValueError("New-token limit must be between 1 and 512")
        if n > MAX_INPUT_TOKENS:
            raise ValueError(f"Prompt is {n} tokens; limit is {MAX_INPUT_TOKENS} for this GPU. Start a new chat or shorten the prompt. Images were not truncated.")
        emit("trace", message="Chat template applied; starting deterministic inference.", input_tokens=n,
             max_new_tokens=max_new, training=False)
        from transformers import TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
        stop_event = self.stop

        class StopRequested(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop_event.is_set()

        streamer = TextIteratorStreamer(self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=0.5)
        errors, outputs = [], []
        inputs = inputs.to("cuda:0")
        kwargs = dict(inputs, streamer=streamer, max_new_tokens=max_new, do_sample=False,
                      stopping_criteria=StoppingCriteriaList([StopRequested()]), logits_to_keep=1)

        def work():
            try:
                with self.torch.inference_mode():
                    outputs.append(self.model.generate(**kwargs))
            except BaseException as error:
                errors.append(error)
                streamer.end()

        tick = time.monotonic()
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        text = ""
        exhausted = False
        try:
            while True:
                try:
                    piece = next(streamer)
                except queue.Empty:
                    if not thread.is_alive():
                        break
                    continue
                except StopIteration:
                    exhausted = True
                    break
                text += piece
                if piece:
                    emit("token", text=piece)
        finally:
            if thread.is_alive() and not exhausted:
                self.stop.set()
            thread.join()
        if errors:
            raise RuntimeError(str(errors[0])) from errors[0]
        if text:
            self.history.extend([current, {"role": "assistant", "content": text}])
        tokens = int(outputs[0].shape[1] - n) if outputs else 0
        emit("done", text=text, seconds=round(time.monotonic() - tick, 2),
             generated_tokens=tokens, input_tokens=n, stopped=self.stop.is_set(),
             limit_reached=tokens >= max_new, gpu_gib=round(self.torch.cuda.memory_allocated() / 2**30, 2))


HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multimodal model interactions</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#17212c;font:15px system-ui,sans-serif}
header{padding:20px 26px;background:#122c3a;color:white}h1{margin:0;font-size:23px}header p{margin:6px 0 0;color:#c2d9df}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(300px,1fr);gap:18px;padding:20px;max-width:1550px;margin:auto}
.card{background:white;border:1px solid #d7dfe6;border-radius:12px;padding:18px}.row{display:flex;gap:9px;align-items:center;flex-wrap:wrap}
select,input,textarea,button{font:inherit;border:1px solid #bcc9d2;border-radius:7px;padding:9px}select{max-width:100%;flex:1}
button{cursor:pointer;background:#edf2f5;color:#17212c}button.primary{background:#086879;color:white;border-color:#086879}button:disabled{opacity:.5;cursor:default}
textarea{width:100%;resize:vertical}label{display:block;margin:12px 0 6px;font-weight:600}small,.muted{color:#526575}#status{margin:12px 0;color:#086879}
#conversation{height:390px;overflow:auto;border:1px solid #e1e7ec;border-radius:8px;padding:10px;margin:12px 0;background:#fafcfd}
.message{padding:12px;border-radius:9px;margin:8px 0;background:#eaf2f5;white-space:pre-wrap;overflow-wrap:anywhere}.assistant{background:#f0f3e9}.role{font-size:12px;font-weight:700;margin-bottom:7px;color:#405460}
.gallery{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}.gallery img{max-width:160px;max-height:150px;object-fit:contain;border-radius:6px}.preview{position:relative}.preview button{position:absolute;right:0;top:0;padding:2px 6px}
#trace{height:400px;overflow:auto;background:#10232c;color:#d6e8ed;font:12px ui-monospace,monospace;padding:12px;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere}
#inputs{white-space:pre-wrap;overflow-wrap:anywhere;max-height:350px;overflow:auto;font:12px ui-monospace,monospace}details{margin:12px 0}summary{cursor:pointer}.error{color:#a31c2c!important}
@media(max-width:900px){main{grid-template-columns:1fr}#conversation{height:330px}}
</style>
<header><h1>Multimodal model interactions</h1><p>Local chat with real image attachments · no training · conversation stays in memory</p></header>
<main><section class="card">
<label for="model">Model</label><div class="row"><select id="model"></select><button id="load" onclick="run('load')">Load model</button><button id="unload" onclick="action('unload')">Unload</button><button id="clear" onclick="action('clear')">New chat</button></div>
<div id="status" role="status">Checking downloaded models…</div>
<details><summary>System instruction</summary><textarea id="system" rows="4"></textarea></details>
<div id="conversation" aria-live="polite"></div>
<label for="prompt">Your prompt</label><textarea id="prompt" rows="4" placeholder="Ask a question about an image, or follow up on the previous reply…"></textarea>
<label for="files">Images</label><input id="files" type="file" accept="image/*" multiple><small> Select actual image files, from your device. The model receives decoded pixels. Up to 6 images in a conversation.</small>
<div id="attachments" class="gallery"></div>
<div class="row"><label for="tokens">Max new tokens</label><input id="tokens" type="number" min="1" max="512" value="128" style="width:90px"><button id="send" class="primary" onclick="run('send')">Send</button><button id="stop" onclick="stopRun()" disabled>Stop generation</button></div>
<details><summary>Add a labelled demonstration without asking the model</summary>
<p class="muted">Attach its image and write its prompt above, then supply the answer here. Repeat for a second example, and use Send for the unlabelled image.</p>
<input id="expected" placeholder="Known answer, e.g. hateful" style="width:100%"><button id="example" onclick="addExample()" style="margin-top:8px">Add demonstration</button></details>
</section><aside class="card"><h2 style="margin-top:0;font-size:18px">Trace</h2><p class="muted">Processing steps, timings, token counts and device use. These are not hidden model reasoning.</p><div id="trace" aria-live="polite"></div>
<details open><summary>Messages sent to the model</summary><p class="muted">Images are summarised by dimensions here; the real request contains their pixels.</p><pre id="inputs">No prompt sent yet.</pre></details></aside></main>
<script>
const TOKEN=__TOKEN__, DEFAULT_SYSTEM=__SYSTEM__;
const $=id=>document.getElementById(id);let images=[],busy=false,replyNode=null,pendingUser=null;
$('system').value=DEFAULT_SYSTEM;
function status(text,error=false){$('status').textContent=text;$('status').className=error?'error':''}
function trace(text){$('trace').textContent+=new Date().toLocaleTimeString()+'  '+text+'\n';$('trace').scrollTop=$('trace').scrollHeight}
function setBusy(value){busy=value;['send','load','unload','clear','example','model','files'].forEach(id=>$(id).disabled=value);$('stop').disabled=!value}
function message(role,text,pictures=[]){const box=document.createElement('div');box.className='message '+(role==='Model'?'assistant':'');const who=document.createElement('div');who.className='role';who.textContent=role;box.append(who);if(pictures.length){const gallery=document.createElement('div');gallery.className='gallery';pictures.forEach(p=>{const img=document.createElement('img');img.src=p.data;img.alt=p.name||'Attached image';gallery.append(img)});box.append(gallery)}const body=document.createElement('div');body.textContent=text;box.append(body);$('conversation').append(box);$('conversation').scrollTop=$('conversation').scrollHeight;return body}
function renderImages(){$('attachments').replaceChildren();images.forEach((picture,i)=>{const wrapper=document.createElement('div');wrapper.className='preview';const img=document.createElement('img');img.src=picture.data;img.alt=picture.name;const button=document.createElement('button');button.textContent='×';button.title='Remove image';button.onclick=()=>{images.splice(i,1);renderImages()};wrapper.append(img,button);$('attachments').append(wrapper)})}
$('files').addEventListener('change',async e=>{try{const selected=[...e.target.files];if(images.length+selected.length>6)throw Error('Attach at most 6 images.');const pending=await Promise.all(selected.map(file=>new Promise((resolve,reject)=>{if(file.size>10*1024*1024)return reject(Error('Each image must be at most 10 MB.'));const reader=new FileReader();reader.onload=()=>resolve({name:file.name,data:reader.result});reader.onerror=()=>reject(Error('Could not read '+file.name));reader.readAsDataURL(file)})));images.push(...pending);renderImages()}catch(err){status(err.message,true)}finally{e.target.value=''}});
async function api(path,payload){const response=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Session-Token':TOKEN},body:JSON.stringify(payload)});if(!response.ok){const value=await response.json();throw Error(value.error||response.statusText)}return response}
function payload(){return {model:$('model').value,prompt:$('prompt').value,images,system:$('system').value,max_new_tokens:Number($('tokens').value)}}
async function catalog(){const response=await fetch('/api/models');const data=await response.json();$('model').replaceChildren();data.models.forEach(m=>{const option=document.createElement('option');option.value=m.key;option.textContent=m.title+' — '+m.status;option.disabled=!m.available;$('model').append(option)});const available=data.models.find(m=>m.available);if(available){$('model').value=available.key;status('Ready. Load a model or send your first prompt.')}else status('No complete supported checkpoint found. Check Google Drive.',true)}
function event(value){if(value.kind==='trace'){const extras={...value};delete extras.kind;delete extras.message;trace(value.message+(Object.keys(extras).length?' '+JSON.stringify(extras):''));status(value.message)}else if(value.kind==='inputs'){$('inputs').textContent=JSON.stringify(value.messages,null,2)}else if(value.kind==='reset'){$('conversation').replaceChildren();replyNode=null;if(pendingUser)message('You',pendingUser.prompt,pendingUser.images);trace(value.message)}else if(value.kind==='token'){if(!replyNode)replyNode=message('Model','');replyNode.textContent+=value.text;$('conversation').scrollTop=$('conversation').scrollHeight}else if(value.kind==='done'){trace(JSON.stringify(value));status(value.stopped?'Generation stopped.':`Done · ${value.generated_tokens} tokens · ${value.seconds}s`);if(value.limit_reached)trace('Output reached the token limit; it may be incomplete.')}else if(value.kind==='error'){trace('ERROR: '+value.message);status(value.message,true)}}
async function run(which){if(busy)return;const data=payload();if(which==='send'&&!data.prompt.trim()&&!data.images.length)return status('Write a prompt or attach an image.',true);replyNode=null;pendingUser=which==='send'?data:null;setBusy(true);try{const response=await api(which,data);if(which==='send'){message('You',data.prompt,data.images);$('prompt').value='';images=[];renderImages()}const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';while(true){const {value,done}=await reader.read();buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});let at;while((at=buffer.indexOf('\n'))>=0){const line=buffer.slice(0,at);buffer=buffer.slice(at+1);if(line.trim())event(JSON.parse(line))}if(done)break}if(buffer.trim())event(JSON.parse(buffer))}catch(err){status(err.message,true);trace('ERROR: '+err.message)}finally{pendingUser=null;setBusy(false)}}
async function action(which){if(busy)return;try{await api(which,{});$('conversation').replaceChildren();$('inputs').textContent='No prompt sent yet.';status(which==='unload'?'Model unloaded; GPU memory released.':'New chat. Model remains loaded.');trace(which==='unload'?'Model unloaded.':'Conversation cleared.')}catch(err){status(err.message,true)}}
async function addExample(){if(busy)return;const data={...payload(),answer:$('expected').value};try{await api('example',data);message('Demonstration prompt',data.prompt,data.images);message('Known answer (provided by you)',data.answer);$('prompt').value='';$('expected').value='';images=[];renderImages();trace('Added labelled example without model generation.');status('Demonstration added.')}catch(err){status(err.message,true)}}
async function stopRun(){try{await api('stop',{});trace('Stop requested. Loading cannot be interrupted; generation stops at the next token.')}catch(err){status(err.message,true)}}
$('prompt').addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter')run('send')});catalog().catch(err=>status(err.message,true));
</script></html>'''


def server_for(chat, port):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def json_response(self, data, status=200):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/api/models":
                self.json_response({"models": chat.catalog()})
            elif self.path == "/":
                raw = HTML.replace("__TOKEN__", json.dumps(token)).replace("__SYSTEM__", json.dumps(DEFAULT_SYSTEM)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.json_response({"error": "Not found"}, 404)

        def do_POST(self):
            locked = False
            try:
                if self.headers.get("X-Session-Token") != token:
                    self.json_response({"error": "Invalid local session"}, 403)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError("Request exceeds 64 MB or has no body")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/stop":
                    chat.stop.set()
                    self.json_response({"ok": True})
                    return
                locked = chat.lock.acquire(blocking=False)
                if not locked:
                    self.json_response({"error": "Another operation is running"}, 409)
                    return
                if self.path in ("/api/load", "/api/send"):
                    chat.stop.clear()
                    self.stream(payload)
                elif self.path == "/api/clear":
                    chat.history.clear()
                    chat.context_model = chat.name
                    self.json_response({"ok": True})
                elif self.path == "/api/unload":
                    chat.unload()
                    self.json_response({"ok": True})
                elif self.path == "/api/example":
                    if chat.context_model is not None and payload.get("model") != chat.context_model:
                        raise ValueError("Load the selected model or clear/unload the old model before adding examples")
                    answer = str(payload.get("answer", "")).strip()
                    if not answer:
                        raise ValueError("Supply the demonstration's known answer")
                    current = user_message(str(payload.get("prompt", "")), decode_images(payload.get("images", [])))
                    chat.messages(payload, current)
                    chat.history.extend([current, {"role": "assistant", "content": answer}])
                    chat.context_model = payload.get("model")
                    self.json_response({"ok": True})
                else:
                    self.json_response({"error": "Not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                chat.stop.set()
            except Exception as error:
                self.json_response({"error": str(error)}, 400)
            finally:
                if locked:
                    chat.lock.release()

        def stream(self, payload):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(kind, **values):
                self.wfile.write((json.dumps({"kind": kind, **values}) + "\n").encode())
                self.wfile.flush()

            try:
                if self.path == "/api/load":
                    chat.load(payload["model"], emit)
                else:
                    chat.generate(payload, emit)
            except (BrokenPipeError, ConnectionResetError):
                chat.stop.set()
            except Exception as error:
                emit("error", message=str(error))
            finally:
                # The failed loader's traceback must be released before collecting
                # partially loaded tensors and returning cached memory to CUDA.
                if chat.model is None and chat.torch is not None:
                    gc.collect()
                    if chat.torch.cuda.is_available():
                        chat.torch.cuda.empty_cache()

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    chat = Chat()
    try:
        server = server_for(chat, args.port)
    except OSError as error:
        raise SystemExit(f"Cannot start local server: {error}. Try --port 7861.")
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Model interactions: {url}\nKeep this terminal open. Ctrl+C stops the app. No training or automatic downloads.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        chat.stop.set()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
