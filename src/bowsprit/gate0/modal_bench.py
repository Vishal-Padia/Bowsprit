from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

from bowsprit.config import (
    DEFAULT_K_VALUES,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_WARMUP_REQUESTS,
    MODAL_APP_NAME,
    MODAL_HF_VOLUME_NAME,
    MODAL_RESULTS_VOLUME_NAME,
    OFFICIAL_DRAFTER_ID,
    RESULTS_DIR,
    TARGET_MODEL_ID,
    assert_capstan_modal_profile,
)

app = modal.App(MODAL_APP_NAME)

hf_cache_vol = modal.Volume.from_name(MODAL_HF_VOLUME_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(MODAL_RESULTS_VOLUME_NAME, create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "vllm>=0.21.0",
        "httpx>=0.27.0",
        "huggingface_hub>=0.27.0",
        "hf_transfer>=0.1.8",
        "transformers>=4.50.0",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/root/.cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("bowsprit")
)


def parse_prometheus_spec_metrics(metrics_text: str) -> dict[str, Any]:
    """Parse vLLM Prometheus speculative-decoding counters from /metrics text."""
    counters: dict[str, float] = {
        "num_drafts": 0.0,
        "num_draft_tokens": 0.0,
        "num_accepted_tokens": 0.0,
    }
    per_pos: dict[int, float] = {}

    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        # Match both with and without _total suffix
        m_pos = re.match(
            r'^vllm:spec_decode_num_accepted_tokens_per_pos(?:_total)?\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)',
            line,
        )
        if m_pos:
            pos = int(m_pos.group(1))
            per_pos[pos] = per_pos.get(pos, 0.0) + float(m_pos.group(2))
            continue

        for key, metric in (
            ("num_drafts", "vllm:spec_decode_num_drafts"),
            ("num_draft_tokens", "vllm:spec_decode_num_draft_tokens"),
            ("num_accepted_tokens", "vllm:spec_decode_num_accepted_tokens"),
        ):
            if line.startswith(metric):
                # Ensure exact metric name (don't match accepted_tokens_per_pos for accepted_tokens)
                rest = line[len(metric) :]
                if rest.startswith("_total"):
                    rest = rest[len("_total") :]
                if rest.startswith("{") or rest.startswith(" "):
                    val_str = line.rsplit(" ", 1)[-1]
                    try:
                        counters[key] += float(val_str)
                    except ValueError:
                        pass
                break

    return {**counters, "accepted_per_pos": per_pos}


def _wait_for_server(base_url: str, proc: subprocess.Popen[str], timeout_s: int = 600) -> None:
    import httpx

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"vLLM server exited early (code {proc.returncode}):\n{out[-4000:]}")
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout_s}s.")


def _stream_completion(
    client: Any,
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Send a single batch-1 streaming greedy completion and record TTFT/TPOT/e2e."""
    payload = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    chunks: list[str] = []
    usage: dict[str, Any] = {}
    t_start = time.perf_counter()
    t_first: float | None = None

    with client.stream("POST", f"{base_url}/v1/completions", json=payload, timeout=120.0) as resp:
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
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(text)

    t_end = time.perf_counter()
    e2e_s = t_end - t_start
    ttft_s = (t_first - t_start) if t_first is not None else e2e_s
    decode_s = max(0.0, e2e_s - ttft_s)

    output_text = "".join(chunks)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    tpot_s = (decode_s / max(completion_tokens - 1, 1)) if completion_tokens > 0 else None

    return {
        "output_text": output_text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "e2e_s": e2e_s,
        "tpot_s": tpot_s,
    }


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def run_arm(
    arm_name: str,
    speculative_k: int | None,
    prefix_cache_mode: str,
    prompts_jsonl: str,
    run_id: str,
    warmup_n: int = DEFAULT_WARMUP_REQUESTS,
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    batch_invariant: bool = False,
) -> dict[str, Any]:
    """Run one (arm, k, cache_mode) benchmark configuration on a single A100-80GB."""
    import httpx
    import torch
    import vllm
    from transformers import AutoTokenizer

    assert prefix_cache_mode in ("cached", "uncached")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)
    raw_rows = [json.loads(line) for line in prompts_jsonl.splitlines() if line.strip()]

    rendered_prompts: list[dict[str, Any]] = []
    skipped_too_long = 0
    for row in raw_rows:
        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tools=row["tools"],
            tokenize=False,
            add_generation_prompt=True,
        )
        n_toks = len(tokenizer.encode(rendered, add_special_tokens=False))
        if n_toks > 4096:
            skipped_too_long += 1
            continue
        rendered_prompts.append(
            {
                "id": row["id"],
                "schema_hash": row["schema_hash"],
                "rendered_prompt": rendered,
                "prompt_len_tokens": n_toks,
            }
        )

    # Launch vLLM OpenAI server locally inside the container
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

    env = os.environ.copy()
    if batch_invariant:
        env["VLLM_BATCH_INVARIANT"] = "1"

    print(f"[{arm_name}/{prefix_cache_mode}] Starting vLLM {vllm.__version__} on {gpu_name}")
    print(f"[{arm_name}/{prefix_cache_mode}] Command: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    records: list[dict[str, Any]] = []
    try:
        _wait_for_server(base_url, proc)
        hf_cache_vol.commit()

        with httpx.Client() as client:
            # Warm-up pass (CUDA graphs, Triton kernels)
            warmup_slice = rendered_prompts[: min(warmup_n, len(rendered_prompts))]
            print(f"[{arm_name}/{prefix_cache_mode}] Running {len(warmup_slice)} warm-up requests...")
            for item in warmup_slice:
                _stream_completion(
                    client, base_url, TARGET_MODEL_ID, item["rendered_prompt"], max_tokens=32
                )

            # Timed evaluation pass (batch size 1, sequential)
            print(f"[{arm_name}/{prefix_cache_mode}] Evaluating {len(rendered_prompts)} prompts...")
            for idx, item in enumerate(rendered_prompts):
                if prefix_cache_mode == "cached":
                    # Pre-warm this prompt's KV cache with a 1-token request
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
                        "schema_hash": item["schema_hash"],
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

                if (idx + 1) % 50 == 0 or (idx + 1) == len(rendered_prompts):
                    print(f"[{arm_name}/{prefix_cache_mode}] {idx + 1}/{len(rendered_prompts)} done")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

    meta = {
        "run_id": run_id,
        "arm_name": arm_name,
        "speculative_k": speculative_k,
        "prefix_cache_mode": prefix_cache_mode,
        "batch_invariant": batch_invariant,
        "target_model": TARGET_MODEL_ID,
        "drafter_model": OFFICIAL_DRAFTER_ID if speculative_k is not None else None,
        "vllm_version": str(vllm.__version__),
        "torch_version": str(torch.__version__),
        "gpu_name": str(gpu_name),
        "num_evaluated": len(records),
        "skipped_too_long": skipped_too_long,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    out_dir = Path("/results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm_name}_{prefix_cache_mode}.json"
    payload = {"meta": meta, "records": records}
    payload_str = json.dumps(payload)
    out_path.write_text(payload_str, encoding="utf-8")
    results_vol.commit()

    return json.loads(payload_str)


@app.function(
    image=modal.Image.debian_slim(python_version="3.12").add_local_python_source("bowsprit"),
    timeout=14400,
    volumes={"/results": results_vol},
)
def run_suite(
    jobs: list[tuple[str, int | None, str]],
    prompts_jsonl: str,
    run_id: str,
    warmup_n: int,
    max_tokens: int,
    batch_invariant: bool,
    parallel: bool,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Remote coordinator so `modal run --detach` keeps all arms alive if disconnected."""
    outputs: list[tuple[str, str, dict[str, Any]]] = []
    if parallel:
        handles = [
            (
                arm_name,
                mode,
                run_arm.spawn(
                    arm_name=arm_name,
                    speculative_k=k,
                    prefix_cache_mode=mode,
                    prompts_jsonl=prompts_jsonl,
                    run_id=run_id,
                    warmup_n=warmup_n,
                    max_tokens=max_tokens,
                    batch_invariant=batch_invariant,
                ),
            )
            for arm_name, k, mode in jobs
        ]
        for arm_name, mode, handle in handles:
            outputs.append((arm_name, mode, handle.get()))
    else:
        for arm_name, k, mode in jobs:
            res = run_arm.remote(
                arm_name=arm_name,
                speculative_k=k,
                prefix_cache_mode=mode,
                prompts_jsonl=prompts_jsonl,
                run_id=run_id,
                warmup_n=warmup_n,
                max_tokens=max_tokens,
                batch_invariant=batch_invariant,
            )
            outputs.append((arm_name, mode, res))
    return outputs


@app.local_entrypoint()
def main(
    eval_file: str = "data/toolcalls/gate0_eval_500.jsonl",
    k_values: str = "",
    modes: str = "cached,uncached",
    smoke: bool = False,
    batch_invariant: bool = False,
    parallel: bool = False,
    run_id: str = "",
) -> None:
    """Launch Gate 0 arms on Modal (strictly under profile 'capstan')."""
    assert_capstan_modal_profile()

    eval_path = Path(eval_file)
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Eval file not found: {eval_path}. "
            "Run `uv run python -m bowsprit.data.prepare_toolcalls` first."
        )

    lines = [ln for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if smoke:
        lines = lines[:10]
        ks = [int(x) for x in (k_values or "1,3").split(",") if x.strip()]
        cache_modes = [m.strip() for m in (modes if modes != "cached,uncached" else "cached").split(",")]
        warmup_n = 3
    else:
        ks = [int(x) for x in k_values.split(",") if x.strip()] if k_values else list(DEFAULT_K_VALUES)
        cache_modes = [m.strip() for m in modes.split(",") if m.strip()]
        warmup_n = DEFAULT_WARMUP_REQUESTS

    prompts_jsonl = "\n".join(lines) + "\n"
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime(
        "gate0_smoke_%Y%m%d_%H%M%S" if smoke else "gate0_%Y%m%d_%H%M%S"
    )

    jobs: list[tuple[str, int | None, str]] = []
    for mode in cache_modes:
        jobs.append(("A_target_only", None, mode))
        for k in ks:
            jobs.append((f"B_official_k{k}", k, mode))

    print(f"Run ID: {resolved_run_id} | Prompts: {len(lines)} | Jobs: {len(jobs)} | Parallel: {parallel}")
    local_out_dir = RESULTS_DIR / resolved_run_id
    local_out_dir.mkdir(parents=True, exist_ok=True)

    results = run_suite.remote(
        jobs=jobs,
        prompts_jsonl=prompts_jsonl,
        run_id=resolved_run_id,
        warmup_n=warmup_n,
        max_tokens=DEFAULT_MAX_NEW_TOKENS,
        batch_invariant=batch_invariant,
        parallel=parallel,
    )
    for arm_name, mode, result in results:
        out_file = local_out_dir / f"{arm_name}_{mode}.json"
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved {out_file}")

    print(f"\nAll Gate 0 results saved to: {local_out_dir}")
    print(f"Analyze with: uv run python -m bowsprit.gate0.analyze --run-dir {local_out_dir}")
