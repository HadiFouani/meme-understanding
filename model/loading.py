"""On-demand pinned Hugging Face downloads; no weights are loaded at import time."""
from .registry import spec_for
from .storage import base_directory


def download_model(name, config):
    from huggingface_hub import snapshot_download
    spec = spec_for(name)
    return snapshot_download(
        repo_id=spec.repo_id, revision=spec.revision,
        local_dir=str(base_directory(name, spec.revision, config)),
        # Use safetensors, not duplicate legacy weight formats.
        ignore_patterns=["*.bin", "*.pt", "*.pth", "*.onnx", "*.gguf", "original/*"],
    )


def load_model(name, config, *, download=False, for_training=False, allow_custom_code=False):
    import torch
    import transformers
    spec = spec_for(name)
    if spec.custom_code and not allow_custom_code:
        raise RuntimeError("Phi-4 requires its pinned publisher code. Pass allow_custom_code=True after reviewing its requirements; compatibility is not validated here.")
    path = base_directory(name, spec.revision, config)
    if download:
        download_model(name, config)
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint not downloaded. Run the explicit download command first: {path}")
    cls = getattr(transformers, spec.class_name, None)
    if cls is None:
        raise RuntimeError(f"Installed transformers lacks {spec.class_name}; check model/metadata/environment.json")
    dtype_arg = "torch_dtype" if spec.custom_code else "dtype"
    kwargs = {"local_files_only": True, "trust_remote_code": spec.custom_code,
              dtype_arg: getattr(torch, config["dtype"]), "attn_implementation": config["attention"]}
    if config["quantization"] == "4bit":
        if not torch.cuda.is_available():
            raise RuntimeError("The configured bitsandbytes 4-bit loading requires a CUDA GPU")
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, config["dtype"]))
    elif config["quantization"] != "none":
        raise ValueError("quantization must be 'none' or '4bit'")
    # Training must not use inference-only auto offloading across CPU/disk.
    kwargs["device_map"] = {"": torch.cuda.current_device()} if for_training and torch.cuda.is_available() else "auto"
    processor = transformers.AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=spec.custom_code)
    model = cls.from_pretrained(str(path), **kwargs)
    return model, processor
