"""Inspect native model module paths on the meta device: no real weights/forward/training."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))


def main():
    from accelerate import init_empty_weights
    import transformers
    from model.registry import MODELS
    from model.adaptation import within, lora_targets
    results={}
    for name,spec in MODELS.items():
        if spec.custom_code:
            results[name]={"status":"requires_separate_publisher_compatibility_validation"}
            continue
        config=transformers.AutoConfig.from_pretrained(str(Path(__file__).parent/'metadata'/(spec.repo_id.split('/')[-1]+'.config.json')),local_files_only=True)
        with init_empty_weights():
            model=getattr(transformers,spec.class_name)(config)
        names=[n for n,_ in model.named_modules()]
        paths=[spec.language_prefix,spec.vision_prefix,*spec.connector_prefixes]
        found={p:any(within(n,p) for n in names) for p in paths}
        if not all(found.values()):
            raise RuntimeError(f"Architecture paths differ for {name}: {found}")
        lm_targets=lora_targets(model,spec,"lora_lm")
        both_targets=lora_targets(model,spec,"lora_vision_language")
        if not lm_targets or any(not within(n,spec.language_prefix) for n in lm_targets):
            raise RuntimeError(f"LM-only adapter scope differs for {name}")
        visual_targets=[n for n in both_targets if within(n,spec.vision_prefix)]
        if not visual_targets:
            raise RuntimeError(f"No visual adapter targets for {name}")
        results[name]={"status":"meta_structure_verified", "module_paths":found,
            "lm_lora_target_count":len(lm_targets), "visual_lora_target_count":len(visual_targets),
            "parameter_count":sum(p.numel() for p in model.parameters()),
            "all_parameters_meta":all(p.is_meta for p in model.parameters())}
        print(name,results[name],flush=True)
        del model
    path=Path(__file__).parent/'metadata/architecture_verification.json'
    path.write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
