from __future__ import annotations

import json
import math
import shutil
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
from bowsprit.gate0.b1_probe import _run_arm_in_process
from bowsprit.gate0.gate0b_reload import nemo_image
from bowsprit.gate0.modal_bench import vllm_image

app = modal.App("bowsprit-gate0c")

hf_cache_vol = modal.Volume.from_name(MODAL_HF_VOLUME_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(MODAL_RESULTS_VOLUME_NAME, create_if_missing=True)


def _install_triton_autotune_guard() -> None:
    import triton

    _orig_autotune = triton.autotune

    def _safe_autotune(configs: Any, key: Any, *args: Any, **kwargs: Any) -> Any:
        def _wrap(fn: Any) -> Any:
            valid = set(getattr(fn, "arg_names", ()))
            filtered = [k for k in key if not valid or k in valid]
            return _orig_autotune(configs, filtered, *args, **kwargs)(fn)

        return _wrap

    triton.autotune = _safe_autotune


@app.function(image=nemo_image, timeout=300)
def inspect_nemo_gemma4_api() -> str:
    import inspect

    _install_triton_autotune_guard()
    from nemo_automodel.components.models.gemma4_drafter.composite import Gemma4WithDrafter

    parts = [
        "=== Gemma4WithDrafter.from_pretrained ===",
        inspect.getsource(Gemma4WithDrafter.from_pretrained),
        "=== Gemma4WithDrafter.forward ===",
        inspect.getsource(Gemma4WithDrafter.forward),
    ]
    out = "\n".join(parts)
    print(out)
    return out


def _is_valid_diff(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 16:
        return False
    has_hunk = "@@" in stripped
    has_plus = "\n+" in stripped or stripped.startswith("+")
    has_minus = "\n-" in stripped or stripped.startswith("-")
    return has_hunk or (has_plus and has_minus)


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def generate_target_diffs(
    train_prompts_jsonl: str,
    dataset_name: str = "b1_train_4000_targets.jsonl",
    max_tokens: int = 512,
    force: bool = False,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    results_vol.reload()
    out_dir = Path("/results/gate0c_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / dataset_name

    if out_path.exists() and not force:
        n_existing = sum(1 for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        print(f"[Gate 0c DataGen] Reusing cached {out_path} ({n_existing} valid diffs).")
        return {"targets_path": str(out_path), "num_valid": n_existing, "cached": True}

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)
    raw_rows = [json.loads(ln) for ln in train_prompts_jsonl.splitlines() if ln.strip()]

    kept_rows: list[dict[str, Any]] = []
    rendered_prompts: list[str] = []
    for row in raw_rows:
        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        n_toks = len(tokenizer.encode(rendered, add_special_tokens=False))
        if n_toks <= 3500:
            kept_rows.append(row)
            rendered_prompts.append(rendered)

    print(f"[Gate 0c DataGen] Generating greedy diffs for {len(rendered_prompts)} prompts via vLLM MTP (k=7)...")
    t0 = time.perf_counter()
    llm = LLM(
        model=TARGET_MODEL_ID,
        tensor_parallel_size=1,
        max_model_len=4096,
        dtype="bfloat16",
        speculative_config={
            "method": "mtp",
            "model": OFFICIAL_DRAFTER_ID,
            "num_speculative_tokens": 7,
        },
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outputs = llm.generate(rendered_prompts, sampling_params)
    elapsed_s = time.perf_counter() - t0

    valid_records: list[dict[str, Any]] = []
    total_output_tokens = 0
    for row, prompt_str, out in zip(kept_rows, rendered_prompts, outputs):
        text = out.outputs[0].text
        tok_ids = list(out.outputs[0].token_ids)
        if not _is_valid_diff(text) or len(tok_ids) < 12 or len(tok_ids) > max_tokens:
            continue
        total_output_tokens += len(tok_ids)
        valid_records.append(
            {
                "id": row["id"],
                "repo_hash": row["repo_hash"],
                "rendered_prompt": prompt_str,
                "target_text": text,
                "num_output_tokens": len(tok_ids),
            }
        )

    with out_path.open("w", encoding="utf-8") as f:
        for rec in valid_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    results_vol.commit()

    summary = {
        "targets_path": str(out_path),
        "num_input": len(rendered_prompts),
        "num_valid": len(valid_records),
        "total_output_tokens": total_output_tokens,
        "elapsed_s": round(elapsed_s, 1),
        "cached": False,
    }
    print(f"[Gate 0c DataGen] Done: {json.dumps(summary)}")
    return summary


@app.function(
    image=nemo_image,
    gpu="A100-80GB",
    timeout=10800,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def train_sftkd_drafter(
    targets_path: str,
    run_id: str,
    drafter_num_steps: int = 7,
    epochs: int = 2,
    lr: float = 1e-4,
    grad_accum: int = 16,
    max_seq_len: int = 2048,
    max_steps: int = 0,
) -> dict[str, Any]:
    import random

    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    _install_triton_autotune_guard()
    from nemo_automodel.components.models.gemma4_drafter.composite import Gemma4WithDrafter

    results_vol.reload()
    rows = [json.loads(ln) for ln in Path(targets_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[Gate 0c Train] Loaded {len(rows)} target-generated diff examples from {targets_path}")

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)
    orig_drafter_dir = Path(snapshot_download(repo_id=OFFICIAL_DRAFTER_ID))

    # Pre-tokenize examples
    examples: list[tuple[list[int], list[int]]] = []
    eos_id = tokenizer.eos_token_id
    for row in rows:
        p_ids = tokenizer.encode(row["rendered_prompt"], add_special_tokens=False)
        t_ids = tokenizer.encode(row["target_text"], add_special_tokens=False)
        if eos_id is not None and (not t_ids or t_ids[-1] != eos_id):
            t_ids.append(eos_id)
        if len(p_ids) + len(t_ids) > max_seq_len:
            continue
        input_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        examples.append((input_ids, labels))

    print(
        f"[Gate 0c Train] Tokenized {len(examples)} examples (<= {max_seq_len} tokens), "
        f"drafter_num_steps={drafter_num_steps}, epochs={epochs}, lr={lr}, grad_accum={grad_accum}"
    )

    model = Gemma4WithDrafter.from_pretrained(
        pretrained_model_name_or_path=TARGET_MODEL_ID,
        drafter_path=OFFICIAL_DRAFTER_ID,
        drafter_num_steps=drafter_num_steps,
        drafter_loss_weight=1.0,
        freeze_base_for_drafter=True,
        text_config={"use_cache": True, "output_hidden_states": True},
        torch_dtype=torch.bfloat16,
    )
    model.cuda()

    # Explicitly enforce frozen base + trainable drafter only
    for p in model.base.parameters():
        p.requires_grad_(False)
    for p in model.drafter.parameters():
        p.requires_grad_(True)
    model.base.eval()
    model.drafter.train()

    trainable_params = [p for p in model.drafter.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[Gate 0c Train] Trainable drafter params: {n_trainable:,}")

    total_opt_steps = max(1, (len(examples) * epochs) // grad_accum)
    if max_steps > 0:
        total_opt_steps = min(total_opt_steps, max_steps)
    warmup_steps = max(1, int(0.03 * total_opt_steps))

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    rng = random.Random(42)
    t_start = time.perf_counter()
    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    loss_history: list[dict[str, float]] = []

    optimizer.zero_grad(set_to_none=True)

    import torch.nn.functional as F

    for epoch in range(epochs):
        rng.shuffle(examples)
        for input_ids, labels in examples:
            inp = torch.tensor([input_ids], dtype=torch.long, device="cuda")
            lbl = torch.tensor([labels], dtype=torch.long, device="cuda")
            attn = torch.ones_like(inp)

            out = model(input_ids=inp, attention_mask=attn)
            base_logits = out.logits.detach()  # [1, T, V]
            seq_len = inp.size(1)

            # Exact multi-step forward KL distillation on response tokens only:
            # Round k at position t predicts token t + k + 1, matching base_logits[:, t + k, :].
            round_losses: list[torch.Tensor] = []
            for k_idx, d_logits in enumerate(out.drafter_logits):
                shift = k_idx + 1
                if shift >= seq_len:
                    break
                target_lbl = lbl[0, shift:]  # [T - shift]
                valid = target_lbl != -100
                if not bool(valid.any()):
                    continue
                student_sel = d_logits[0, : seq_len - shift, :][valid]  # [N_resp, V]
                teacher_sel = base_logits[0, k_idx : seq_len - 1, :][valid]  # [N_resp, V]
                log_p_s = F.log_softmax(student_sel.float(), dim=-1)
                p_t = F.softmax(teacher_sel.float(), dim=-1)
                kl_k = F.kl_div(log_p_s, p_t, reduction="batchmean", log_target=False)
                round_losses.append(kl_k)

            if not round_losses:
                continue
            loss = torch.stack(round_losses).mean()
            scaled_loss = loss / grad_accum
            scaled_loss.backward()

            running_loss += float(loss.detach().item())
            micro_step += 1

            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    avg_loss = running_loss / grad_accum
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed_m = (time.perf_counter() - t_start) / 60.0
                    print(
                        f"[Gate 0c Train] epoch={epoch + 1}/{epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={avg_loss:.4f} lr={cur_lr:.2e} elapsed={elapsed_m:.1f}m"
                    )
                    loss_history.append({"step": float(opt_step), "loss": avg_loss, "lr": cur_lr})
                running_loss = 0.0

                if opt_step >= total_opt_steps:
                    break
            else:
                # Keep running_loss accumulating across the grad_accum window
                pass

        if opt_step >= total_opt_steps:
            break

    train_elapsed_s = time.perf_counter() - t_start

    # Gate 0b-verified export: drop tied lm_head.weight, preserve official config.json
    dest_dir = Path("/results") / run_id / "trained_drafter_c"
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    for p in orig_drafter_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            shutil.copy2(p, dest_dir / p.name)

    orig_cfg = json.loads((orig_drafter_dir / "config.json").read_text(encoding="utf-8"))
    tie_emb = bool(orig_cfg.get("tie_word_embeddings", True))
    sd = {
        k: v.detach().to(torch.bfloat16).cpu().contiguous()
        for k, v in model.drafter.state_dict().items()
        if not (tie_emb and k == "lm_head.weight")
    }
    save_file(sd, str(dest_dir / "model.safetensors"))
    results_vol.commit()

    train_summary = {
        "run_id": run_id,
        "trained_drafter_dir": str(dest_dir),
        "num_tensors_exported": len(sd),
        "num_examples": len(examples),
        "epochs": epochs,
        "drafter_num_steps": drafter_num_steps,
        "opt_steps": opt_step,
        "train_elapsed_s": round(train_elapsed_s, 1),
        "train_gpu_hours": round(train_elapsed_s / 3600.0, 3),
        "loss_history": loss_history,
    }
    (Path("/results") / run_id / "train_summary.json").write_text(
        json.dumps(train_summary, indent=2), encoding="utf-8"
    )
    results_vol.commit()
    print(f"[Gate 0c Train] Exported {len(sd)} tensors to {dest_dir} in {train_elapsed_s / 60:.1f} min")
    return train_summary


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    timeout=5400,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def eval_gate0c(
    val_prompts_jsonl: str,
    trained_drafter_dir: str,
    run_id: str,
    k: int = 7,
    warmup_n: int = 5,
) -> dict[str, Any]:
    import torch
    import vllm
    from transformers import AutoTokenizer

    results_vol.reload()
    gpu_name = str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown")
    vllm_version = str(vllm.__version__)
    torch_version = str(torch.__version__)
    print(f"=== Gate 0c Eval on single GPU: {gpu_name} | vLLM {vllm_version} | k={k} ===")

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)
    raw_rows = [json.loads(ln) for ln in val_prompts_jsonl.splitlines() if ln.strip()]

    val_prompts: list[dict[str, Any]] = []
    for row in raw_rows:
        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        val_prompts.append(
            {
                "id": row["id"],
                "rendered_prompt": rendered,
                "prompt_len_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
                "old_code_token_ids": tokenizer.encode(row["old_code"], add_special_tokens=False),
            }
        )

    arms_to_run = [
        ("A_target_only", None),
        ("B_official_k7", {"method": "mtp", "model": OFFICIAL_DRAFTER_ID, "num_speculative_tokens": k}),
        ("C_sftkd_k7", {"method": "mtp", "model": trained_drafter_dir, "num_speculative_tokens": k}),
    ]

    out_dir = Path("/results") / run_id / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}

    for arm_key, spec in arms_to_run:
        res = _run_arm_in_process(
            arm_key=arm_key,
            surface="Gate0c_B1_val",
            speculative_config=spec,
            rendered_prompts=val_prompts,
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

    return {"run_id": run_id, "gpu_name": gpu_name, "arms": outputs}


@app.function(
    image=modal.Image.debian_slim(python_version="3.12").add_local_python_source("bowsprit"),
    timeout=14400,
)
def run_gate0c_suite(
    train_prompts_jsonl: str,
    val_prompts_jsonl: str,
    run_id: str,
    drafter_num_steps: int = 7,
    epochs: int = 2,
    lr: float = 1e-4,
    grad_accum: int = 16,
    max_steps: int = 0,
    eval_k: int = 7,
) -> dict[str, Any]:
    data_summary = generate_target_diffs.remote(train_prompts_jsonl=train_prompts_jsonl)
    train_summary = train_sftkd_drafter.remote(
        targets_path=data_summary["targets_path"],
        run_id=run_id,
        drafter_num_steps=drafter_num_steps,
        epochs=epochs,
        lr=lr,
        grad_accum=grad_accum,
        max_steps=max_steps,
    )
    eval_results = eval_gate0c.remote(
        val_prompts_jsonl=val_prompts_jsonl,
        trained_drafter_dir=train_summary["trained_drafter_dir"],
        run_id=run_id,
        k=eval_k,
    )
    return {
        "run_id": run_id,
        "data_summary": data_summary,
        "train_summary": train_summary,
        "eval_results": eval_results,
    }


@app.local_entrypoint()
def main(
    train_file: str = "data/code_edits_b1/train_prompts.jsonl",
    val_file: str = "data/code_edits_b1/val_prompts.jsonl",
    drafter_num_steps: int = 7,
    epochs: int = 2,
    lr: float = 1e-4,
    grad_accum: int = 16,
    max_steps: int = 0,
    eval_k: int = 7,
    inspect_only: bool = False,
    run_id: str = "",
) -> None:
    assert_capstan_modal_profile()

    if inspect_only:
        inspect_nemo_gemma4_api.remote()
        return

    train_jsonl = Path(train_file).read_text(encoding="utf-8")
    val_jsonl = Path(val_file).read_text(encoding="utf-8")
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("gate0c_%Y%m%d_%H%M%S")

    print(f"Launching Gate 0c suite: run_id={resolved_run_id} | k={eval_k} | epochs={epochs} | lr={lr}")
    result = run_gate0c_suite.remote(
        train_prompts_jsonl=train_jsonl,
        val_prompts_jsonl=val_jsonl,
        run_id=resolved_run_id,
        drafter_num_steps=drafter_num_steps,
        epochs=epochs,
        lr=lr,
        grad_accum=grad_accum,
        max_steps=max_steps,
        eval_k=eval_k,
    )

    local_out_dir = RESULTS_DIR / resolved_run_id
    local_out_dir.mkdir(parents=True, exist_ok=True)
    (local_out_dir / "data_summary.json").write_text(
        json.dumps(result["data_summary"], indent=2), encoding="utf-8"
    )
    (local_out_dir / "train_summary.json").write_text(
        json.dumps(result["train_summary"], indent=2), encoding="utf-8"
    )
    for arm_key, arm_data in result["eval_results"]["arms"].items():
        (local_out_dir / f"{arm_key}.json").write_text(
            json.dumps(arm_data, indent=2), encoding="utf-8"
        )
    print(f"\nSaved Gate 0c results to: {local_out_dir}")
