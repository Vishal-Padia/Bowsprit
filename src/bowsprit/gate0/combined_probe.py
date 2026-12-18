from __future__ import annotations

import json
import os
import subprocess
import sys
import time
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
from bowsprit.gate0.modal_bench import (
    _stream_completion,
    _wait_for_server,
    parse_prometheus_spec_metrics,
    vllm_image,
)

app = modal.App("bowsprit-combined-probe")

hf_cache_vol = modal.Volume.from_name(MODAL_HF_VOLUME_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(MODAL_RESULTS_VOLUME_NAME, create_if_missing=True)


def _run_single_arm_in_process(
    *,
    arm_key: str,
    part: str,
    speculative_k: int | None,
    prefix_cache_mode: str,
    rendered_prompts: list[dict[str, Any]],
    tokenizer: Any,
    vllm_version: str,
    torch_version: str,
    gpu_name: str,
    run_id: str,
    warmup_n: int,
    max_tokens: int,
) -> dict[str, Any]:
    import httpx

    base_url = "http://127.0.0.1:8000"
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        TARGET_MODEL_ID,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "8192",
        "--dtype",
        "bfloat16",
        "--disable-log-requests",
    ]
    if prefix_cache_mode == "cached":
        cmd.append("--enable-prefix-caching")
    else:
        cmd.append("--no-enable-prefix-caching")

    if speculative_k is not None:
        spec_cfg = {
            "method": "mtp",
            "model": OFFICIAL_DRAFTER_ID,
            "num_speculative_tokens": speculative_k,
        }
        cmd.extend(["--speculative-config", json.dumps(spec_cfg)])

    print(f"[{arm_key}] Starting vLLM {vllm_version} on {gpu_name} (k={speculative_k}, mode={prefix_cache_mode})")
    proc = subprocess.Popen(
        cmd,
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    records: list[dict[str, Any]] = []
    try:
        _wait_for_server(base_url, proc)

        with httpx.Client() as client:
            warmup_slice = rendered_prompts[: min(warmup_n, len(rendered_prompts))]
            print(f"[{arm_key}] Running {len(warmup_slice)} warm-up requests (excluded from metrics)...")
            for item in warmup_slice:
                _stream_completion(
                    client, base_url, TARGET_MODEL_ID, item["rendered_prompt"], max_tokens=32
                )

            print(f"[{arm_key}] Evaluating {len(rendered_prompts)} prompts...")
            for idx, item in enumerate(rendered_prompts):
                if prefix_cache_mode == "cached":
                    _stream_completion(
                        client, base_url, TARGET_MODEL_ID, item["rendered_prompt"], max_tokens=1
                    )

                m_before = parse_prometheus_spec_metrics(
                    client.get(f"{base_url}/metrics", timeout=10.0).text
                )
                timing = _stream_completion(
                    client, base_url, TARGET_MODEL_ID, item["rendered_prompt"], max_tokens=max_tokens
                )
                m_after = parse_prometheus_spec_metrics(
                    client.get(f"{base_url}/metrics", timeout=10.0).text
                )

                d_drafts = m_after["num_drafts"] - m_before["num_drafts"]
                d_draft_tokens = m_after["num_draft_tokens"] - m_before["num_draft_tokens"]
                d_accepted = m_after["num_accepted_tokens"] - m_before["num_accepted_tokens"]
                d_per_pos = {
                    str(pos): m_after["accepted_per_pos"].get(pos, 0.0)
                    - m_before["accepted_per_pos"].get(pos, 0.0)
                    for pos in sorted(
                        set(m_before["accepted_per_pos"]) | set(m_after["accepted_per_pos"])
                    )
                }
                mal = (1.0 + d_accepted / d_drafts) if d_drafts > 0 else None
                acc_rate = (d_accepted / d_draft_tokens) if d_draft_tokens > 0 else None
                output_token_ids = tokenizer.encode(timing["output_text"], add_special_tokens=False)

                records.append(
                    {
                        "id": item["id"],
                        "prompt_tokens": timing["prompt_tokens"] or item["prompt_len_tokens"],
                        "completion_tokens": timing["completion_tokens"] or len(output_token_ids),
                        "ttft_s": timing["ttft_s"],
                        "decode_s": timing["decode_s"],
                        "e2e_s": timing["e2e_s"],
                        "tpot_s": timing["tpot_s"],
                        "num_drafts": d_drafts,
                        "num_draft_tokens": d_draft_tokens,
                        "num_accepted_tokens": d_accepted,
                        "accepted_per_pos": d_per_pos,
                        "mal": mal,
                        "acceptance_rate": acc_rate,
                        "output_text": timing["output_text"],
                        "output_token_ids": output_token_ids,
                    }
                )

                if (idx + 1) % 25 == 0 or (idx + 1) == len(rendered_prompts):
                    print(f"[{arm_key}] {idx + 1}/{len(rendered_prompts)} done")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        time.sleep(3.0)

    meta = {
        "run_id": run_id,
        "part": part,
        "arm_key": arm_key,
        "speculative_k": speculative_k,
        "prefix_cache_mode": prefix_cache_mode,
        "target_model": TARGET_MODEL_ID,
        "drafter_model": OFFICIAL_DRAFTER_ID if speculative_k is not None else None,
        "vllm_version": vllm_version,
        "torch_version": torch_version,
        "gpu_name": gpu_name,
        "num_evaluated": len(records),
        "max_tokens": max_tokens,
        "warmup_n": warmup_n,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return {"meta": meta, "records": records}


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    timeout=7200,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def run_combined_probe(
    toolcall_prompts_jsonl: str,
    codeedit_prompts_jsonl: str,
    run_id: str,
    warmup_n: int = 5,
) -> dict[str, Any]:
    import torch
    import vllm
    from transformers import AutoTokenizer

    gpu_name = str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown")
    vllm_version = str(vllm.__version__)
    torch_version = str(torch.__version__)
    print(f"=== Combined Probe on single GPU: {gpu_name} | vLLM {vllm_version} | run_id={run_id} ===")

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)

    # Render Part A (50 tool-call prompts)
    part_a_prompts: list[dict[str, Any]] = []
    for line in toolcall_prompts_jsonl.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tools=row["tools"],
            tokenize=False,
            add_generation_prompt=True,
        )
        n_toks = len(tokenizer.encode(rendered, add_special_tokens=False))
        if n_toks <= 4096:
            part_a_prompts.append(
                {"id": row["id"], "rendered_prompt": rendered, "prompt_len_tokens": n_toks}
            )

    # Render Part B (50 fast-apply code-edit prompts)
    part_b_prompts: list[dict[str, Any]] = []
    for line in codeedit_prompts_jsonl.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        n_toks = len(tokenizer.encode(rendered, add_special_tokens=False))
        if n_toks <= 4096:
            part_b_prompts.append(
                {"id": row["id"], "rendered_prompt": rendered, "prompt_len_tokens": n_toks}
            )

    schedule: list[dict[str, Any]] = [
        # Part A: 50 tool-call prompts, target-only (for divergence/baseline) + k in {3, 5, 7, 10}
        {"arm_key": "partA_A_target_only", "part": "A_toolcalls", "k": None, "mode": "cached", "prompts": part_a_prompts, "max_tokens": 256},
        {"arm_key": "partA_B_official_k3", "part": "A_toolcalls", "k": 3, "mode": "cached", "prompts": part_a_prompts, "max_tokens": 256},
        {"arm_key": "partA_B_official_k5", "part": "A_toolcalls", "k": 5, "mode": "cached", "prompts": part_a_prompts, "max_tokens": 256},
        {"arm_key": "partA_B_official_k7", "part": "A_toolcalls", "k": 7, "mode": "cached", "prompts": part_a_prompts, "max_tokens": 256},
        {"arm_key": "partA_B_official_k10", "part": "A_toolcalls", "k": 10, "mode": "cached", "prompts": part_a_prompts, "max_tokens": 256},
        # Part B: 50 fast-apply code-edit prompts, target-only + k in {3, 5, 7}
        {"arm_key": "partB_A_target_only", "part": "B_code_edits", "k": None, "mode": "uncached", "prompts": part_b_prompts, "max_tokens": 1024},
        {"arm_key": "partB_B_official_k3", "part": "B_code_edits", "k": 3, "mode": "uncached", "prompts": part_b_prompts, "max_tokens": 1024},
        {"arm_key": "partB_B_official_k5", "part": "B_code_edits", "k": 5, "mode": "uncached", "prompts": part_b_prompts, "max_tokens": 1024},
        {"arm_key": "partB_B_official_k7", "part": "B_code_edits", "k": 7, "mode": "uncached", "prompts": part_b_prompts, "max_tokens": 1024},
    ]

    out_dir = Path("/results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    all_outputs: dict[str, Any] = {"run_id": run_id, "gpu_name": gpu_name, "arms": {}}

    for spec in schedule:
        arm_key = spec["arm_key"]
        try:
            res = _run_single_arm_in_process(
                arm_key=arm_key,
                part=spec["part"],
                speculative_k=spec["k"],
                prefix_cache_mode=spec["mode"],
                rendered_prompts=spec["prompts"],
                tokenizer=tokenizer,
                vllm_version=vllm_version,
                torch_version=torch_version,
                gpu_name=gpu_name,
                run_id=run_id,
                warmup_n=warmup_n,
                max_tokens=spec["max_tokens"],
            )
            payload_str = json.dumps(res)
            (out_dir / f"{arm_key}.json").write_text(payload_str, encoding="utf-8")
            results_vol.commit()
            all_outputs["arms"][arm_key] = json.loads(payload_str)
        except Exception as exc:
            err_payload = {"error": f"{type(exc).__name__}: {exc}", "arm_key": arm_key}
            (out_dir / f"{arm_key}_ERROR.json").write_text(json.dumps(err_payload), encoding="utf-8")
            results_vol.commit()
            all_outputs["arms"][arm_key] = err_payload
            print(f"[{arm_key}] ERROR: {exc}")

    return all_outputs


@app.local_entrypoint()
def main(
    toolcall_file: str = "data/toolcalls/gate0_eval_500.jsonl",
    codeedit_file: str = "data/code_edits/probe_50.jsonl",
    n_toolcalls: int = 50,
    n_codeedits: int = 50,
    warmup_n: int = 5,
    run_id: str = "",
) -> None:
    assert_capstan_modal_profile()

    tc_lines = [
        ln for ln in Path(toolcall_file).read_text(encoding="utf-8").splitlines() if ln.strip()
    ][:n_toolcalls]
    ce_lines = [
        ln for ln in Path(codeedit_file).read_text(encoding="utf-8").splitlines() if ln.strip()
    ][:n_codeedits]

    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("combined_probe_%Y%m%d_%H%M%S")
    print(
        f"Launching single-GPU combined probe: run_id={resolved_run_id} | "
        f"Part A={len(tc_lines)} toolcalls | Part B={len(ce_lines)} code-edits | warmup={warmup_n}"
    )

    result = run_combined_probe.remote(
        toolcall_prompts_jsonl="\n".join(tc_lines) + "\n",
        codeedit_prompts_jsonl="\n".join(ce_lines) + "\n",
        run_id=resolved_run_id,
        warmup_n=warmup_n,
    )

    local_out_dir = RESULTS_DIR / resolved_run_id
    local_out_dir.mkdir(parents=True, exist_ok=True)
    for arm_key, arm_data in result["arms"].items():
        (local_out_dir / f"{arm_key}.json").write_text(
            json.dumps(arm_data, indent=2), encoding="utf-8"
        )
    print(f"\nSaved combined probe results to: {local_out_dir}")
    print(f"Analyze with: uv run python -m bowsprit.gate0.analyze_probe --run-dir {local_out_dir}")
