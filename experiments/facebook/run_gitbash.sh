#!/usr/bin/env bash
# Run one explicit stage at a time. Nothing is run by creating this file.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$repo_root"
fb_python="${FB_PYTHON:-$(command -v python || true)}"
if [[ ! -f "$fb_python" ]]; then
    fb_python="$repo_root/.venv/Scripts/python.exe"
fi
if [[ ! -f "$fb_python" ]]; then
    printf '%s\n' 'Python executable unavailable. Set FB_PYTHON to your working Python path.' >&2
    exit 1
fi
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
config="$repo_root/experiments/facebook/config.laptop.json"
stage="${1:-help}"
[[ $# -eq 0 ]] || shift
mode="${1:-}"
case "$stage" in
    cache-model)
        "$fb_python" -m experiments.facebook.checkpoint_cache --config "$config" --execute-copy
        ;;
    0)
        "$fb_python" -m unittest experiments.facebook.tests.test_protocol experiments.facebook.tests.test_laptop experiments.facebook.tests.test_checkpoint_cache experiments.facebook.tests.test_adapter_placement
        "$fb_python" -c 'import sys, torch; print("Python:", sys.executable); print("CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable"); print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory/2**30,2) if torch.cuda.is_available() else 0)'
        ;;
    1)
        case "${mode:-audit}" in
            audit|freeze)
                "$fb_python" -m experiments.facebook.prepare --config "$config" --mode "${mode:-audit}" --execute-preparation
                ;;
            review-files)
                fb_protocol="$("$fb_python" -c 'import sys; from experiments.facebook.common import load_config; print(load_config(sys.argv[1])["data"].get("split_protocol", "strict"))' "$config")"
                if [[ "$fb_protocol" == official ]]; then
                    printf '%s\n' 'Official baseline: template review is not required. Use stage 1 freeze, then stage 2 quick.'
                    exit 0
                fi
                destination="$repo_root/experiments/facebook/reviews"
                mkdir -p -- "$destination"
                for name in near_duplicate_review template_review; do
                    extension=csv
                    [[ "$name" != template_review ]] || extension=json
                    original="$repo_root/experiments/facebook/prepared/$name.todo.$extension"
                    target="$destination/$name.$extension"
                    if [[ ! -e "$target" ]]; then
                        cp -- "$original" "$target"
                    fi
                done
                printf '%s\n' 'Review files copied without overwriting existing edits.' \
                    'Complete duplicate decisions and template-family review before running stage 1 freeze.' \
                    "$destination"
                ;;
            *) printf '%s\n' 'Stage 1: audit | review-files | freeze' >&2; exit 2 ;;
        esac
        ;;
    2)
        case "${mode:-quick}" in
            quick)
                "$fb_python" -m experiments.facebook.baseline --config "$config" --variants standard --shots 0 2 --demo-set balanced_pair_1 --execute-inference
                ;;
            matrix)
                "$fb_python" -m experiments.facebook.baseline --config "$config" --execute-inference
                ;;
            *) printf '%s\n' 'Stage 2: quick | matrix' >&2; exit 2 ;;
        esac
        ;;
    3)
        case "${mode:-check}" in
            check)
                "$fb_python" -m experiments.facebook.train_laptop --config "$config" --max-steps 2 --execute-training
                ;;
            pilot)
                "$fb_python" -m experiments.facebook.train_laptop --config "$config" --max-steps 8 --execute-training
                ;;
            evaluate)
                [[ $# -ge 2 ]] || { printf '%s\n' 'Usage: bash experiments/facebook/run_gitbash.sh 3 evaluate "runs/run/adapter"' >&2; exit 2; }
                "$fb_python" -m experiments.facebook.baseline --config "$config" --adapter "$2" --variants standard --shots 0 2 --demo-set balanced_pair_1 --execute-inference
                ;;
            *) printf '%s\n' 'Stage 3: check | pilot | evaluate ADAPTER_DIRECTORY' >&2; exit 2 ;;
        esac
        ;;
    4)
        case "$mode" in
            prompting)
                "$fb_python" -m experiments.facebook.baseline --config "$config" --shots 16 --execute-inference
                ;;
            qlora)
                "$fb_python" -m experiments.facebook.train_laptop --config "$config" --scale matched --max-steps 4 --execute-training
                ;;
            wsp-start)
                "$fb_python" -m experiments.facebook.wsp start --config "$config" --execute-wsp
                ;;
            wsp-evaluate)
                [[ $# -ge 3 ]] || { printf '%s\n' 'Stage 4 wsp-evaluate requires RUN_DIRECTORY and CANDIDATE_JSON' >&2; exit 2; }
                "$fb_python" -m experiments.facebook.wsp evaluate --config "$config" --run "$2" --candidate "$3" --execute-wsp
                ;;
            wsp-select)
                [[ $# -ge 2 ]] || { printf '%s\n' 'Stage 4 wsp-select requires RUN_DIRECTORY' >&2; exit 2; }
                "$fb_python" -m experiments.facebook.wsp select --config "$config" --run "$2" --execute-wsp
                ;;
            *) printf '%s\n' 'Optional stage 4: prompting | qlora | wsp-start | wsp-evaluate RUN PATCH | wsp-select RUN' ;;
        esac
        ;;
    *)
        printf '%s\n' 'Usage: bash experiments/facebook/run_gitbash.sh STAGE [MODE] [PATHS]' \
            'cache-model: copy and verify existing Drive weights to SSD, with resume support' \
            '0: synthetic tests and GPU information' \
            '1 audit | review-files | freeze: prepare and review splits' \
            '2 quick | matrix: validation prompting baselines' \
            '3 check | pilot | evaluate ADAPTER: experimental laptop QLoRA' \
            '4 prompting | qlora | wsp-start | wsp-evaluate RUN PATCH | wsp-select RUN: optional matched comparison'
        ;;
esac
