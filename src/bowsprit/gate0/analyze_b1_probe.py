from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bowsprit.gate0.analyze import compute_greedy_divergence


def label_copied_tokens(
    output_ids: list[int],
    prompt_code_ids: list[int],
    min_span: int = 3,
) -> list[bool]:
    """Label each output token True if it belongs to a >= min_span contiguous match in old_code."""
    n = len(output_ids)
    copied = [False] * n
    if n < min_span or len(prompt_code_ids) < min_span:
        return copied

    # Index all min_span-grams in prompt_code_ids
    ngrams: set[tuple[int, ...]] = {
        tuple(prompt_code_ids[i : i + min_span])
        for i in range(len(prompt_code_ids) - min_span + 1)
    }
    for i in range(n - min_span + 1):
        if tuple(output_ids[i : i + min_span]) in ngrams:
            for j in range(i, i + min_span):
                copied[j] = True
    return copied


def reconstruct_token_acceptance_from_chunks(
    rec: dict[str, Any],
    k: int,
    step_gap_ms: float = 4.0,
) -> tuple[list[int], list[bool], dict[str, float]] | None:
    """Reconstruct per-token (token_id, was_accepted_draft) from SSE step bursts.

    In batch-1 speculative decoding, each verification step emits `m` tokens in a tight
    burst (< 1 ms apart, while consecutive steps are ~15-25 ms apart):
      - The first `m - 1` tokens in the burst are accepted draft tokens (True).
      - The last token in the burst is the bonus / rejection-recovery token (False
        for draft acceptance, i.e., the draft token at this position was rejected
        when `m < k + 1`, or it is the free bonus token when `m == k + 1`).
    """
    events = rec.get("chunk_events") or []
    if not events or k <= 0:
        return None

    # Group events into verification step bursts using timestamp gaps
    bursts: list[list[int]] = []
    cur_tokens: list[int] = []
    prev_t: float | None = None

    for ev in events:
        t = float(ev["t_rel_ms"])
        toks = list(ev.get("token_ids") or [])
        if not toks:
            continue
        if prev_t is not None and (t - prev_t) >= step_gap_ms and cur_tokens:
            bursts.append(cur_tokens)
            cur_tokens = []
        cur_tokens.extend(toks)
        prev_t = t
    if cur_tokens:
        bursts.append(cur_tokens)

    # First burst is prefill (1st token); subsequent bursts are speculative steps
    if len(bursts) <= 1:
        return None

    spec_bursts = bursts[1:]
    flat_ids: list[int] = []
    # For each token emitted during a speculative step:
    # - accepted draft tokens: up to min(len(b) - 1, k) tokens are accepted drafts
    # - the final token of a burst with len(b) <= k corresponds to a draft rejection at that slot
    # - if len(b) == k + 1, all k drafts were accepted + 1 bonus token (no rejection)
    token_outcomes: list[bool] = []  # True = accepted draft token, False = rejected slot (recovered by target)
    rec_drafts = 0
    rec_accepted = 0

    for b in spec_bursts:
        m = len(b)
        rec_drafts += 1
        n_acc = min(max(m - 1, 0), k)
        rec_accepted += n_acc
        for idx, tid in enumerate(b):
            if idx < n_acc:
                flat_ids.append(tid)
                token_outcomes.append(True)
            elif m <= k:
                # Target recovery token at the exact position where the draft was rejected
                flat_ids.append(tid)
                token_outcomes.append(False)
            else:
                # m == k + 1: bonus token (not a draft proposal, exclude from draft acc denominator)
                pass

    prom_drafts = float(rec.get("num_drafts") or 0.0)
    prom_acc = float(rec.get("num_accepted_tokens") or 0.0)
    diagnostics = {
        "rec_drafts": float(rec_drafts),
        "prom_drafts": prom_drafts,
        "rec_accepted": float(rec_accepted),
        "prom_accepted": prom_acc,
    }
    return flat_ids, token_outcomes, diagnostics


def summarize_arm(
    arm_data: dict[str, Any],
    ref_by_id: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    if "error" in arm_data:
        return {"arm_key": arm_data["arm_key"], "error": arm_data["error"]}

    meta = arm_data["meta"]
    recs = arm_data["records"]
    by_id = {r["id"]: r for r in recs}
    shared_ids = sorted(set(by_id) & set(ref_by_id)) if ref_by_id else sorted(by_id)

    e2e = np.array([by_id[i]["e2e_s"] for i in shared_ids], dtype=float)
    decode = np.array([by_id[i]["decode_s"] for i in shared_ids], dtype=float)
    tpot = np.array(
        [by_id[i]["tpot_s"] for i in shared_ids if by_id[i]["tpot_s"] is not None],
        dtype=float,
    )
    comp_toks = np.array([by_id[i]["completion_tokens"] for i in shared_ids], dtype=float)

    total_drafts = sum(float(by_id[i].get("num_drafts") or 0.0) for i in shared_ids)
    total_draft_tokens = sum(float(by_id[i].get("num_draft_tokens") or 0.0) for i in shared_ids)
    total_accepted = sum(float(by_id[i].get("num_accepted_tokens") or 0.0) for i in shared_ids)
    mal = (1.0 + total_accepted / total_drafts) if total_drafts > 0 else None
    acc_rate = (total_accepted / total_draft_tokens) if total_draft_tokens > 0 else None

    per_pos_totals: dict[int, float] = {}
    for i in shared_ids:
        for pos_str, val in (by_id[i].get("accepted_per_pos") or {}).items():
            p = int(pos_str)
            per_pos_totals[p] = per_pos_totals.get(p, 0.0) + float(val)
    alpha_per_pos = (
        {p: per_pos_totals[p] / total_drafts for p in sorted(per_pos_totals)}
        if total_drafts > 0
        else {}
    )

    # Copy fraction across all output tokens
    total_out = 0
    total_copied = 0
    # Split acceptance via SSE burst reconstruction (validated against Prometheus)
    k = meta.get("speculative_k")
    copied_acc, copied_tot = 0, 0
    changed_acc, changed_tot = 0, 0
    rec_drafts_sum, prom_drafts_sum = 0.0, 0.0
    rec_acc_sum, prom_acc_sum = 0.0, 0.0

    for i in shared_ids:
        r = by_id[i]
        out_ids = r.get("output_token_ids") or []
        old_ids = r.get("old_code_token_ids") or []
        c_mask = label_copied_tokens(out_ids, old_ids, min_span=3)
        total_out += len(out_ids)
        total_copied += sum(c_mask)

        if k is not None:
            recon = reconstruct_token_acceptance_from_chunks(r, int(k))
            if recon is not None:
                flat_ids, outcomes, diag = recon
                rec_drafts_sum += diag["rec_drafts"]
                prom_drafts_sum += diag["prom_drafts"]
                rec_acc_sum += diag["rec_accepted"]
                prom_acc_sum += diag["prom_accepted"]
                flat_copied = label_copied_tokens(flat_ids, old_ids, min_span=3)
                for is_acc, is_cop in zip(outcomes, flat_copied):
                    if is_cop:
                        copied_tot += 1
                        copied_acc += int(is_acc)
                    else:
                        changed_tot += 1
                        changed_acc += int(is_acc)

    copy_fraction = (total_copied / total_out) if total_out > 0 else 0.0
    copied_acc_rate = (copied_acc / copied_tot) if copied_tot > 0 else None
    changed_acc_rate = (changed_acc / changed_tot) if changed_tot > 0 else None
    # Expected MAL in a homogeneous regime with acceptance p: (1 - p^(k+1)) / (1 - p)
    def _est_mal(p: float | None, k_val: int | None) -> float | None:
        if p is None or k_val is None:
            return None
        if abs(1.0 - p) < 1e-6:
            return float(k_val + 1)
        return float((1.0 - p ** (k_val + 1)) / (1.0 - p))

    div = (
        compute_greedy_divergence(ref_by_id, by_id, shared_ids)
        if ref_by_id is not None
        else {"divergence_rate": 0.0, "num_diverged": 0}
    )

    return {
        "arm_key": meta["arm_key"],
        "k": k,
        "method": meta.get("speculative_method"),
        "gpu_name": meta["gpu_name"],
        "n": len(shared_ids),
        "mal": mal,
        "acceptance_rate": acc_rate,
        "alpha_per_pos": alpha_per_pos,
        "copy_fraction": copy_fraction,
        "copied_acc": copied_acc_rate,
        "changed_acc": changed_acc_rate,
        "copied_mal_est": _est_mal(copied_acc_rate, k),
        "changed_mal_est": _est_mal(changed_acc_rate, k),
        "recon_draft_ratio": (rec_drafts_sum / prom_drafts_sum) if prom_drafts_sum > 0 else None,
        "recon_acc_ratio": (rec_acc_sum / prom_acc_sum) if prom_acc_sum > 0 else None,
        "tpot_med_ms": float(np.median(tpot) * 1000.0) if len(tpot) else float("nan"),
        "e2e_med_ms": float(np.median(e2e) * 1000.0) if len(e2e) else float("nan"),
        "decode_share": float(np.sum(decode) / np.sum(e2e)) if float(np.sum(e2e)) > 0 else 0.0,
        "out_toks_med": float(np.median(comp_toks)) if len(comp_toks) else 0.0,
        "out_toks_mean": float(np.mean(comp_toks)) if len(comp_toks) else 0.0,
        "divergence_rate": div["divergence_rate"],
        "num_diverged": div["num_diverged"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze B1 diff-only + B2 completion probe.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--b2-ref-dir",
        type=Path,
        default=Path("results/combined_probe_20261216_104417"),
        help="Previous combined probe directory containing B2 target-only and k=3,5,7.",
    )
    args = parser.parse_args()

    arms: dict[str, dict[str, Any]] = {}
    gpu_names: set[str] = set()
    for fp in sorted(args.run_dir.glob("*.json")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        key = data.get("meta", {}).get("arm_key") or data.get("arm_key") or fp.stem
        arms[key] = data
        if "meta" in data and "gpu_name" in data["meta"]:
            gpu_names.add(data["meta"]["gpu_name"])

    lines: list[str] = [
        f"# B1 (Diff-Only) + B2 (Full-File Completion) Probe Report (`{args.run_dir.name}`)",
        f"**GPU(s):** {', '.join(sorted(gpu_names)) or 'unknown'} (all arms sequential in single container)",
        "",
    ]

    # Part B1 table
    b1_keys = [
        "B1_A_target_only",
        "B1_B_official_k3",
        "B1_B_official_k5",
        "B1_B_official_k7",
        "B1_B_official_k10",
    ]
    b1_ref = arms.get("B1_A_target_only")
    b1_ref_by_id = {r["id"]: r for r in b1_ref["records"]} if b1_ref and "records" in b1_ref else None

    lines.append("## B1: Diff-Only / Edit-Block Code Edits (50 CommitPackFT prompts, uncached)")
    lines.append("")
    lines.append(
        "| Arm | k | MAL | Acc (overall) | Acc (copied) | Acc (changed/new) | Copy frac | "
        "Med TPOT (ms) | Med e2e (ms) | Out toks (med/mean) | Greedy div |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    b1_sums: list[dict[str, Any]] = []
    for key in b1_keys:
        if key not in arms:
            continue
        s = summarize_arm(arms[key], None if key == "B1_A_target_only" else b1_ref_by_id)
        b1_sums.append(s)
        if "error" in s:
            lines.append(f"| `{key}` | — | ERROR | `{s['error'][:50]}` | — | — | — | — | — | — | — |")
            continue
        fmt = lambda v: f"{v:.3f}" if v is not None else "—"
        lines.append(
            f"| `{key}` | {s['k'] or '—'} | {fmt(s['mal'])} | {fmt(s['acceptance_rate'])} | "
            f"{fmt(s['copied_acc'])} | **{fmt(s['changed_acc'])}** | {s['copy_fraction'] * 100:.1f}% | "
            f"{s['tpot_med_ms']:.2f} | {s['e2e_med_ms']:.1f} | "
            f"{s['out_toks_med']:.0f} / {s['out_toks_mean']:.1f} | "
            f"{s['divergence_rate'] * 100:.1f}% ({s['num_diverged']}/{s['n']}) |"
        )

    lines.append("")
    lines.append("**B1 per-position acceptance & burst-reconstruction check vs Prometheus:**")
    for s in b1_sums:
        if "error" in s or not s.get("alpha_per_pos"):
            continue
        alpha_str = ", ".join(f"α_{p + 1}={v:.3f}" for p, v in sorted(s["alpha_per_pos"].items()))
        chk = (
            f"recon/prom drafts={s['recon_draft_ratio']:.2f}, acc={s['recon_acc_ratio']:.2f}"
            if s.get("recon_draft_ratio") is not None
            else "n/a"
        )
        lines.append(
            f"- `{s['arm_key']}` (k={s['k']}): {alpha_str} | "
            f"est MAL copied={s['copied_mal_est']:.2f}, changed={s['changed_mal_est']:.2f} ({chk})"
        )
    lines.append("")

    # Part B2 completion table
    b2_ref_file = args.b2_ref_dir / "partB_A_target_only.json"
    b2_ref_by_id = None
    if b2_ref_file.exists():
        b2_ref_data = json.loads(b2_ref_file.read_text(encoding="utf-8"))
        b2_ref_by_id = {r["id"]: r for r in b2_ref_data["records"]}

    lines.append("## B2 Completion: Full-File Rewrite (`k=10` MTP + `n-gram` Prompt Lookup)")
    lines.append("")
    lines.append(
        "| Arm | Method / k | MAL | Acc (overall) | Acc (copied) | Acc (changed/new) | Copy frac | "
        "Med TPOT (ms) | Med e2e (ms) | Out toks (med/mean) | Greedy div |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for key in ("B2_B_official_k10", "B2_ngram_k10"):
        if key not in arms:
            continue
        s = summarize_arm(arms[key], b2_ref_by_id)
        if "error" in s:
            lines.append(f"| `{key}` | — | ERROR | `{s['error'][:50]}` | — | — | — | — | — | — | — |")
            continue
        fmt = lambda v: f"{v:.3f}" if v is not None else "—"
        lines.append(
            f"| `{key}` | `{s['method']}` / {s['k']} | {fmt(s['mal'])} | {fmt(s['acceptance_rate'])} | "
            f"{fmt(s['copied_acc'])} | {fmt(s['changed_acc'])} | {s['copy_fraction'] * 100:.1f}% | "
            f"{s['tpot_med_ms']:.2f} | {s['e2e_med_ms']:.1f} | "
            f"{s['out_toks_med']:.0f} / {s['out_toks_mean']:.1f} | "
            f"{s['divergence_rate'] * 100:.1f}% ({s['num_diverged']}/{s['n']}) |"
        )
    lines.append("")

    # Pre-registered decision rule
    b1_draft = [s for s in b1_sums if "error" not in s and s.get("k") is not None]
    if b1_draft:
        best_b1 = min(b1_draft, key=lambda x: x["e2e_med_ms"])
        ch_acc = best_b1.get("changed_acc")
        lines.append("## Pre-Registered Decision Rule (B1 vs. Longer-k JSON)")
        lines.append("")
        lines.append(
            f"- **B1 best k (min med e2e):** `k* = {best_b1['k']}` "
            f"(overall Acc = `{best_b1['acceptance_rate']:.3f}`, "
            f"copied Acc = `{best_b1['copied_acc']:.3f}`, "
            f"**changed/new Acc = `{ch_acc:.3f}`**, "
            f"MAL = `{best_b1['mal']:.3f}`, med e2e = `{best_b1['e2e_med_ms']:.1f} ms`)"
        )
        lines.append("")
        if ch_acc is not None and ch_acc <= 0.80:
            lines.append(
                "**VERDICT: B1 changed-token acceptance ≤ 0.80 — CODE EDITS (B1) become the primary Bowsprit surface.**"
            )
        elif ch_acc is not None and ch_acc > 0.85:
            lines.append(
                "**VERDICT: B1 changed-token acceptance > 0.85 — LONGER-k JSON wins; proceed to Gate 0b on JSON.**"
            )
        else:
            lines.append(
                "**VERDICT: B1 changed-token acceptance is in the 0.80–0.85 borderline band — inspect per-position tails vs. longer-k JSON.**"
            )

    report = "\n".join(lines) + "\n"
    report_path = args.run_dir / "b1_probe_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
