from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

from bowsprit.config import (
    MODAL_HF_VOLUME_NAME,
    MODAL_RESULTS_VOLUME_NAME,
    OFFICIAL_DRAFTER_ID,
    RESULTS_DIR,
    TARGET_MODEL_ID,
    assert_capstan_modal_profile,
)
from bowsprit.gate0.b1_probe import (
    _build_diff_only_messages,
    _extract_old_code_from_probe_row,
    _run_arm_in_process,
)
from bowsprit.gate0.modal_bench import vllm_image

app = modal.App("bowsprit-gate0b")

hf_cache_vol = modal.Volume.from_name(MODAL_HF_VOLUME_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(MODAL_RESULTS_VOLUME_NAME, create_if_missing=True)

nemo_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "nemo-automodel",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.27.0",
    )
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("bowsprit")
)


def _load_safetensors_dir(model_dir: Path) -> dict[str, Any]:
    from safetensors import safe_open

    tensors: dict[str, Any] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
    return tensors


@app.function(
    image=nemo_image,
    gpu="A100-80GB",
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def export_unchanged_drafter_via_nemo(run_id: str) -> dict[str, Any]:
    import torch
    import triton
    from huggingface_hub import snapshot_download

    # Work around upstream nemo-automodel lora_kernel.py stray 'S' in @triton.autotune(key=...)
    _orig_autotune = triton.autotune

    def _safe_autotune(configs: Any, key: Any, *args: Any, **kwargs: Any) -> Any:
        def _wrap(fn: Any) -> Any:
            valid = set(getattr(fn, "arg_names", ()))
            filtered = [k for k in key if not valid or k in valid]
            return _orig_autotune(configs, filtered, *args, **kwargs)(fn)

        return _wrap

    triton.autotune = _safe_autotune

    from nemo_automodel.components.models.gemma4_drafter.composite import Gemma4WithDrafter

    print(f"[Gate 0b Export] Downloading/locating official HF drafter {OFFICIAL_DRAFTER_ID}...")
    orig_drafter_dir = Path(snapshot_download(repo_id=OFFICIAL_DRAFTER_ID))
    hf_cache_vol.commit()

    print(f"[Gate 0b Export] Loading Gemma4WithDrafter ({TARGET_MODEL_ID} + {OFFICIAL_DRAFTER_ID})...")
    model = Gemma4WithDrafter.from_pretrained(
        pretrained_model_name_or_path=TARGET_MODEL_ID,
        drafter_path=OFFICIAL_DRAFTER_ID,
        drafter_num_steps=4,
        drafter_loss_weight=1.0,
        torch_dtype=torch.bfloat16,
    )

    from safetensors.torch import save_file

    dest_drafter_dir = Path("/results") / run_id / "exported_drafter"
    if dest_drafter_dir.exists():
        shutil.rmtree(dest_drafter_dir)
    dest_drafter_dir.mkdir(parents=True, exist_ok=True)

    adapter = getattr(model.drafter, "state_dict_adapter", None)
    raw_sd = {k: v.detach().cpu().contiguous() for k, v in model.drafter.state_dict().items()}
    if adapter is not None and hasattr(adapter, "to_hf"):
        print(f"[Gate 0b Export] Converting state_dict via {type(adapter).__name__}.to_hf()...")
        hf_sd = {k: v.detach().cpu().contiguous() for k, v in adapter.to_hf(raw_sd).items()}
    else:
        print("[Gate 0b Export] No state_dict_adapter.to_hf(); saving raw model.drafter.state_dict()...")
        hf_sd = raw_sd

    # Copy non-weight metadata files (config.json, tokenizer, etc.) then overwrite config.json from model.drafter.config
    for p in orig_drafter_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            shutil.copy2(p, dest_drafter_dir / p.name)
    if hasattr(model.drafter, "config") and hasattr(model.drafter.config, "save_pretrained"):
        model.drafter.config.save_pretrained(str(dest_drafter_dir))

    save_file(hf_sd, str(dest_drafter_dir / "model.safetensors"))
    print(f"[Gate 0b Export] Wrote {len(hf_sd)} tensors to {dest_drafter_dir / 'model.safetensors'}")

    # Inspect original vs exported safetensors and config
    orig_tensors = _load_safetensors_dir(orig_drafter_dir)
    exp_tensors = _load_safetensors_dir(dest_drafter_dir)

    orig_keys = sorted(orig_tensors.keys())
    exp_keys = sorted(exp_tensors.keys())
    missing_in_export = sorted(set(orig_keys) - set(exp_keys))
    extra_in_export = sorted(set(exp_keys) - set(orig_keys))
    shared_keys = sorted(set(orig_keys) & set(exp_keys))

    max_abs_diff = 0.0
    shape_mismatches: list[str] = []
    dtype_mismatches: list[str] = []
    for k in shared_keys:
        t_orig = orig_tensors[k]
        t_exp = exp_tensors[k]
        if tuple(t_orig.shape) != tuple(t_exp.shape):
            shape_mismatches.append(f"{k}: orig={tuple(t_orig.shape)} vs exp={tuple(t_exp.shape)}")
            continue
        if t_orig.dtype != t_exp.dtype:
            dtype_mismatches.append(f"{k}: orig={t_orig.dtype} vs exp={t_exp.dtype}")
        diff = float((t_orig.float() - t_exp.float()).abs().max().item())
        if diff > max_abs_diff:
            max_abs_diff = diff

    total_params = int(sum(t.numel() for t in orig_tensors.values()))
    orig_config = (
        json.loads((orig_drafter_dir / "config.json").read_text(encoding="utf-8"))
        if (orig_drafter_dir / "config.json").exists()
        else {}
    )
    exp_config = (
        json.loads((dest_drafter_dir / "config.json").read_text(encoding="utf-8"))
        if (dest_drafter_dir / "config.json").exists()
        else {}
    )

    tensor_manifest = [
        {"name": k, "shape": list(orig_tensors[k].shape), "dtype": str(orig_tensors[k].dtype)}
        for k in orig_keys
    ]

    summary = {
        "exported_drafter_dir": str(dest_drafter_dir),
        "exported_files": sorted(p.name for p in dest_drafter_dir.iterdir()),
        "orig_num_tensors": len(orig_keys),
        "exp_num_tensors": len(exp_keys),
        "orig_total_params": total_params,
        "missing_in_export": missing_in_export,
        "extra_in_export": extra_in_export,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "max_abs_weight_diff": max_abs_diff,
        "orig_config": orig_config,
        "exp_config": exp_config,
        "tensor_manifest": tensor_manifest,
    }

    (Path("/results") / run_id / "export_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    results_vol.commit()
    print(
        f"[Gate 0b Export] Done! params={total_params:,} | "
        f"orig_tensors={len(orig_keys)} exp_tensors={len(exp_keys)} | "
        f"missing={len(missing_in_export)} extra={len(extra_in_export)} | "
        f"max_abs_diff={max_abs_diff:.6g}"
    )
    return summary


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def verify_local_reload_in_vllm(
    codeedit_prompts_jsonl: str,
    exported_drafter_dir: str,
    run_id: str,
    k: int = 7,
    warmup_n: int = 5,
) -> dict[str, Any]:
    import torch
    import vllm
    from transformers import AutoTokenizer

    results_vol.reload()
    if not Path(exported_drafter_dir).exists():
        raise FileNotFoundError(f"Exported drafter dir not found on volume: {exported_drafter_dir}")

    gpu_name = str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown")
    vllm_version = str(vllm.__version__)
    torch_version = str(torch.__version__)
    print(f"=== Gate 0b vLLM Reload Check on {gpu_name} | vLLM {vllm_version} | k={k} ===")

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)
    raw_rows = [json.loads(ln) for ln in codeedit_prompts_jsonl.splitlines() if ln.strip()]

    b1_prompts: list[dict[str, Any]] = []
    for row in raw_rows:
        old_code = _extract_old_code_from_probe_row(row)
        b1_rendered = tokenizer.apply_chat_template(
            _build_diff_only_messages(row),
            tokenize=False,
            add_generation_prompt=True,
        )
        b1_prompts.append(
            {
                "id": row["id"],
                "rendered_prompt": b1_rendered,
                "prompt_len_tokens": len(tokenizer.encode(b1_rendered, add_special_tokens=False)),
                "old_code_token_ids": tokenizer.encode(old_code, add_special_tokens=False),
            }
        )

    arms_to_run = [
        (
            "official_hf_k7",
            {"method": "mtp", "model": OFFICIAL_DRAFTER_ID, "num_speculative_tokens": k},
        ),
        (
            "local_nemo_export_k7",
            {"method": "mtp", "model": exported_drafter_dir, "num_speculative_tokens": k},
        ),
    ]

    out_dir = Path("/results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}

    for arm_key, spec in arms_to_run:
        res = _run_arm_in_process(
            arm_key=arm_key,
            surface="Gate0b_B1_diff",
            speculative_config=spec,
            rendered_prompts=b1_prompts,
            tokenizer=tokenizer,
            vllm_version=vllm_version,
            torch_version=torch_version,
            gpu_name=gpu_name,
            run_id=run_id,
            warmup_n=warmup_n,
            max_tokens=512,
        )
        payload_str = json.dumps(res)
        (out_dir / f"{arm_key}.json").write_text(payload_str, encoding="utf-8")
        results_vol.commit()
        outputs[arm_key] = json.loads(payload_str)

    # Compare official HF vs local NeMo export
    ref_recs = {r["id"]: r for r in outputs["official_hf_k7"]["records"]}
    loc_recs = {r["id"]: r for r in outputs["local_nemo_export_k7"]["records"]}
    shared_ids = sorted(set(ref_recs) & set(loc_recs))

    def _agg_mal(recs_map: dict[str, dict[str, Any]]) -> float:
        d = sum(float(recs_map[i].get("num_drafts") or 0.0) for i in shared_ids)
        a = sum(float(recs_map[i].get("num_accepted_tokens") or 0.0) for i in shared_ids)
        return (1.0 + a / d) if d > 0 else 0.0

    mal_hf = _agg_mal(ref_recs)
    mal_loc = _agg_mal(loc_recs)
    mal_rel_diff = abs(mal_loc - mal_hf) / mal_hf if mal_hf > 0 else 1.0

    byte_identical = sum(
        1 for i in shared_ids if ref_recs[i]["output_text"] == loc_recs[i]["output_text"]
    )
    tok_identical = sum(
        1 for i in shared_ids if ref_recs[i]["output_token_ids"] == loc_recs[i]["output_token_ids"]
    )
    passed = (mal_rel_diff <= 0.01) and (byte_identical == len(shared_ids))

    comparison = {
        "gpu_name": gpu_name,
        "vllm_version": vllm_version,
        "k": k,
        "n_prompts": len(shared_ids),
        "mal_official_hf": mal_hf,
        "mal_local_nemo_export": mal_loc,
        "mal_rel_diff": mal_rel_diff,
        "byte_identical_count": byte_identical,
        "token_identical_count": tok_identical,
        "gate0b_pass": passed,
    }
    (out_dir / "gate0b_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    results_vol.commit()
    return comparison


@app.function(
    image=modal.Image.debian_slim(python_version="3.12").add_local_python_source("bowsprit"),
    timeout=5400,
)
def run_gate0b_suite(codeedit_prompts_jsonl: str, run_id: str, k: int = 7, warmup_n: int = 5) -> dict[str, Any]:
    export_summary = export_unchanged_drafter_via_nemo.remote(run_id=run_id)
    comparison = verify_local_reload_in_vllm.remote(
        codeedit_prompts_jsonl=codeedit_prompts_jsonl,
        exported_drafter_dir=export_summary["exported_drafter_dir"],
        run_id=run_id,
        k=k,
        warmup_n=warmup_n,
    )
    return {"run_id": run_id, "export_summary": export_summary, "comparison": comparison}


@app.local_entrypoint()
def main(
    codeedit_file: str = "data/code_edits/probe_50.jsonl",
    n_prompts: int = 50,
    k: int = 7,
    warmup_n: int = 5,
    run_id: str = "",
) -> None:
    assert_capstan_modal_profile()

    ce_lines = [
        ln for ln in Path(codeedit_file).read_text(encoding="utf-8").splitlines() if ln.strip()
    ][:n_prompts]
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("gate0b_%Y%m%d_%H%M%S")
    print(f"Launching Gate 0b round-trip: run_id={resolved_run_id} | prompts={len(ce_lines)} | k={k}")

    result = run_gate0b_suite.remote(
        codeedit_prompts_jsonl="\n".join(ce_lines) + "\n",
        run_id=resolved_run_id,
        k=k,
        warmup_n=warmup_n,
    )

    local_out_dir = RESULTS_DIR / resolved_run_id
    local_out_dir.mkdir(parents=True, exist_ok=True)
    (local_out_dir / "gate0b_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    comp = result["comparison"]
    exp = result["export_summary"]
    print("\n=== Gate 0b Result ===")
    print(f"Drafter params:        {exp['orig_total_params']:,}")
    print(f"Tensors (orig / exp):  {exp['orig_num_tensors']} / {exp['exp_num_tensors']}")
    print(f"Missing / extra keys:  {len(exp['missing_in_export'])} / {len(exp['extra_in_export'])}")
    print(f"Max abs weight diff:   {exp['max_abs_weight_diff']:.6g}")
    print(f"MAL (official HF):     {comp['mal_official_hf']:.4f}")
    print(f"MAL (local export):    {comp['mal_local_nemo_export']:.4f} (rel diff: {comp['mal_rel_diff'] * 100:.3f}%)")
    print(f"Byte-identical:        {comp['byte_identical_count']}/{comp['n_prompts']}")
    print(f"Gate 0b Verdict:       {'PASS' if comp['gate0b_pass'] else 'FAIL'}")
    print(f"Saved summary to:      {local_out_dir / 'gate0b_summary.json'}")
