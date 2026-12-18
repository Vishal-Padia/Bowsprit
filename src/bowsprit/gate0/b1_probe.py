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
    _wait_for_server,
    parse_prometheus_spec_metrics,
    vllm_image,
)

app = modal.App("bowsprit-b1-probe")

hf_cache_vol = modal.Volume.from_name(MODAL_HF_VOLUME_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(MODAL_RESULTS_VOLUME_NAME, create_if_missing=True)

DIFF_ONLY_SYSTEM = (
    "You are a precise code-edit assistant. Given an original source file and an edit instruction, "
    "output ONLY a minimal unified diff (with @@ hunk headers, '-' removed lines, and '+' added lines) "
    "applying the requested edit. Do NOT rewrite unchanged parts of the file. "
    "Do not include explanations or markdown fences."
)


def _extract_old_code_from_probe_row(row: dict[str, Any]) -> str:
    user_text = row["messages"][-1]["content"]
    marker = "Original file:\n"
    end_marker = "\n\nOutput the complete updated file:"
    start = user_text.find(marker)
    if start == -1:
        return user_text
    start += len(marker)
    end = user_text.find(end_marker, start)
    return user_text[start:end] if end != -1 else user_text[start:]


def _build_diff_only_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    old_code = _extract_old_code_from_probe_row(row)
    instruction = row["instruction"]
    user_content = (
        f"Edit instruction:\n{instruction.strip()}\n\n"
        f"Original file:\n{old_code.rstrip()}\n\n"
        "Output ONLY the unified diff:"
    )
    return [
        {"role": "system", "content": DIFF_ONLY_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def _stream_completion_with_chunks(
    client: Any,
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    chunks: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    t_start = time.perf_counter()
    t_first: float | None = None

    with client.stream("POST", f"{base_url}/v1/completions", json=payload, timeout=180.0) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices:
                text = choices[0].get("text") or ""
                if text:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunks.append({"t_rel_ms": (now - t_start) * 1000.0, "text": text})

    t_end = time.perf_counter()
    e2e_s = t_end - t_start
    ttft_s = (t_first - t_start) if t_first is not None else e2e_s
    decode_s = max(0.0, e2e_s - ttft_s)

    output_text = "".join(c["text"] for c in chunks)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    tpot_s = (decode_s / max(completion_tokens - 1, 1)) if completion_tokens > 0 else None

    return {
        "output_text": output_text,
        "chunks": chunks,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "e2e_s": e2e_s,
        "tpot_s": tpot_s,
    }


def _run_arm_in_process(
    *,
    arm_key: str,
    surface: str,
    speculative_config: dict[str, Any] | None,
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
        "--no-enable-prefix-caching",
    ]
    if speculative_config is not None:
        cmd.extend(["--speculative-config", json.dumps(speculative_config)])

    print(f"[{arm_key}] Starting vLLM {vllm_version} on {gpu_name} | spec={speculative_config}")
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
                _stream_completion_with_chunks(
                    client, base_url, TARGET_MODEL_ID, item["rendered_prompt"], max_tokens=32
                )

            print(f"[{arm_key}] Evaluating {len(rendered_prompts)} prompts...")
            for idx, item in enumerate(rendered_prompts):
                m_before = parse_prometheus_spec_metrics(
                    client.get(f"{base_url}/metrics", timeout=10.0).text
                )
                timing = _stream_completion_with_chunks(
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

                # Attach per-chunk token counts for step-burst reconstruction
                chunk_events = [
                    {
                        "t_rel_ms": round(c["t_rel_ms"], 3),
                        "text": c["text"],
                        "token_ids": tokenizer.encode(c["text"], add_special_tokens=False),
                    }
                    for c in timing["chunks"]
                ]

                records.append(
                    {
                        "id": item["id"],
                        "old_code_token_ids": item["old_code_token_ids"],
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
                        "chunk_events": chunk_events,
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
        "surface": surface,
        "arm_key": arm_key,
        "speculative_config": speculative_config,
        "speculative_k": speculative_config.get("num_speculative_tokens")
        if speculative_config
        else None,
        "speculative_method": speculative_config.get("method") if speculative_config else None,
        "target_model": TARGET_MODEL_ID,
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
def run_b1_b2_probe(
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
    print(f"=== B1+B2 Probe on single GPU: {gpu_name} | vLLM {vllm_version} | run_id={run_id} ===")

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)

    raw_rows = [json.loads(ln) for ln in codeedit_prompts_jsonl.splitlines() if ln.strip()]

    b1_prompts: list[dict[str, Any]] = []
    b2_prompts: list[dict[str, Any]] = []
    for row in raw_rows:
        old_code = _extract_old_code_from_probe_row(row)
        old_code_token_ids = tokenizer.encode(old_code, add_special_tokens=False)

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
                "old_code_token_ids": old_code_token_ids,
            }
        )

        b2_rendered = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        b2_prompts.append(
            {
                "id": row["id"],
                "rendered_prompt": b2_rendered,
                "prompt_len_tokens": len(tokenizer.encode(b2_rendered, add_special_tokens=False)),
                "old_code_token_ids": old_code_token_ids,
            }
        )

    schedule: list[dict[str, Any]] = [
        # B1: Unified diff / edit-block only
        {"arm_key": "B1_A_target_only", "surface": "B1_diff_only", "spec": None, "prompts": b1_prompts, "max_tokens": 512},
        {"arm_key": "B1_B_official_k3", "surface": "B1_diff_only", "spec": {"method": "mtp", "model": OFFICIAL_DRAFTER_ID, "num_speculative_tokens": 3}, "prompts": b1_prompts, "max_tokens": 512},
        {"arm_key": "B1_B_official_k5", "surface": "B1_diff_only", "spec": {"method": "mtp", "model": OFFICIAL_DRAFTER_ID, "num_speculative_tokens": 5}, "prompts": b1_prompts, "max_tokens": 512},
        {"arm_key": "B1_B_official_k7", "surface": "B1_diff_only", "spec": {"method": "mtp", "model": OFFICIAL_DRAFTER_ID, "num_speculative_tokens": 7}, "prompts": b1_prompts, "max_tokens": 512},
        {"arm_key": "B1_B_official_k10", "surface": "B1_diff_only", "spec": {"method": "mtp", "model": OFFICIAL_DRAFTER_ID, "num_speculative_tokens": 10}, "prompts": b1_prompts, "max_tokens": 512},
        # B2 completion: full-file k=10 + n-gram prompt lookup baseline
        {"arm_key": "B2_B_official_k10", "surface": "B2_full_file", "spec": {"method": "mtp", "model": OFFICIAL_DRAFTER_ID, "num_speculative_tokens": 10}, "prompts": b2_prompts, "max_tokens": 1024},
        {"arm_key": "B2_ngram_k10", "surface": "B2_full_file", "spec": {"method": "ngram", "num_speculative_tokens": 10, "prompt_lookup_min": 2, "prompt_lookup_max": 5}, "prompts": b2_prompts, "max_tokens": 1024},
    ]

    out_dir = Path("/results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    all_outputs: dict[str, Any] = {"run_id": run_id, "gpu_name": gpu_name, "arms": {}}

    for spec in schedule:
        arm_key = spec["arm_key"]
        try:
            res = _run_arm_in_process(
                arm_key=arm_key,
                surface=spec["surface"],
                speculative_config=spec["spec"],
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
    codeedit_file: str = "data/code_edits/probe_50.jsonl",
    n_codeedits: int = 50,
    warmup_n: int = 5,
    run_id: str = "",
) -> None:
    assert_capstan_modal_profile()

    ce_lines = [
        ln for ln in Path(codeedit_file).read_text(encoding="utf-8").splitlines() if ln.strip()
    ][:n_codeedits]

    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("b1_probe_%Y%m%d_%H%M%S")
    print(
        f"Launching single-GPU B1+B2 probe: run_id={resolved_run_id} | "
        f"prompts={len(ce_lines)} | warmup={warmup_n}"
    )

    result = run_b1_b2_probe.remote(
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
    print(f"\nSaved B1+B2 probe results to: {local_out_dir}")
    print(f"Analyze with: uv run python -m bowsprit.gate0.analyze_b1_probe --run-dir {local_out_dir}")
