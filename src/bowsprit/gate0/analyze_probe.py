from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bowsprit.gate0.analyze import compute_greedy_divergence


def summarize_probe_arm(
    arm_data: dict[str, Any],
    ref_by_id: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    if "error" in arm_data:
        return {"arm_key": arm_data["arm_key"], "error": arm_data["error"]}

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

    div = (
        compute_greedy_divergence(ref_by_id, by_id, shared_ids)
        if ref_by_id is not None
        else {"divergence_rate": 0.0, "exact_match_rate": 1.0, "num_diverged": 0}
    )

    return {
        "arm_key": arm_data["meta"]["arm_key"],
        "k": arm_data["meta"]["speculative_k"],
        "mode": arm_data["meta"]["prefix_cache_mode"],
        "gpu_name": arm_data["meta"]["gpu_name"],
        "n": len(shared_ids),
        "mal": mal,
        "acceptance_rate": acc_rate,
        "alpha_per_pos": alpha_per_pos,
        "tpot_med_ms": float(np.median(tpot) * 1000.0) if len(tpot) else float("nan"),
        "e2e_med_ms": float(np.median(e2e) * 1000.0) if len(e2e) else float("nan"),
        "decode_share": float(np.sum(decode) / np.sum(e2e)) if float(np.sum(e2e)) > 0 else 0.0,
        "out_toks_med": float(np.median(comp_toks)) if len(comp_toks) else 0.0,
        "out_toks_mean": float(np.mean(comp_toks)) if len(comp_toks) else 0.0,
        "divergence_rate": div["divergence_rate"],
        "num_diverged": div["num_diverged"],
    }


def _render_part_table(
    title: str,
    arm_keys: list[str],
    arms: dict[str, dict[str, Any]],
    ref_key: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    ref_data = arms.get(ref_key)
    ref_by_id = (
        {r["id"]: r for r in ref_data["records"]}
        if ref_data and "records" in ref_data
        else None
    )

    lines = [
        f"## {title}",
        "",
        "| Arm | k | n | MAL | Acc | Med TPOT (ms) | Med e2e (ms) | Decode share | Out toks (med / mean) | Greedy div |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summaries: list[dict[str, Any]] = []
    for key in arm_keys:
        if key not in arms:
            continue
        s = summarize_probe_arm(arms[key], None if key == ref_key else ref_by_id)
        summaries.append(s)
        if "error" in s:
            lines.append(f"| `{key}` | — | — | ERROR | `{s['error'][:60]}` | — | — | — | — | — |")
            continue
        mal_s = f"{s['mal']:.3f}" if s["mal"] is not None else "—"
        acc_s = f"{s['acceptance_rate']:.3f}" if s["acceptance_rate"] is not None else "—"
        lines.append(
            f"| `{key}` | {s['k'] or '—'} | {s['n']} | {mal_s} | {acc_s} | "
            f"{s['tpot_med_ms']:.2f} | {s['e2e_med_ms']:.1f} | {s['decode_share'] * 100:.1f}% | "
            f"{s['out_toks_med']:.0f} / {s['out_toks_mean']:.1f} | "
            f"{s['divergence_rate'] * 100:.1f}% ({s['num_diverged']}/{s['n']}) |"
        )

    lines.append("")
    lines.append("**Per-position acceptance (`α_1 .. α_k`):**")
    for s in summaries:
        if "error" in s or not s.get("alpha_per_pos"):
            continue
        alpha_str = ", ".join(f"α_{p + 1}={v:.3f}" for p, v in sorted(s["alpha_per_pos"].items()))
        lines.append(f"- `{s['arm_key']}` (k={s['k']}): {alpha_str}")
    lines.append("")
    return lines, summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze combined single-GPU probe.")
    parser.add_argument("--run-dir", type=Path, required=True)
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
        f"# Combined Probe Report (`{args.run_dir.name}`)",
        f"**GPU(s):** {', '.join(sorted(gpu_names)) or 'unknown'} (all arms sequential in single container)",
        "",
    ]

    part_a_keys = [
        "partA_A_target_only",
        "partA_B_official_k3",
        "partA_B_official_k5",
        "partA_B_official_k7",
        "partA_B_official_k10",
    ]
    part_b_keys = [
        "partB_A_target_only",
        "partB_B_official_k3",
        "partB_B_official_k5",
        "partB_B_official_k7",
    ]

    a_lines, a_sums = _render_part_table(
        "Part A: JSON Tool Calls (50 prompts, cached prefix)", part_a_keys, arms, "partA_A_target_only"
    )
    b_lines, b_sums = _render_part_table(
        "Part B: Fast-Apply Code Edits (50 prompts, uncached)", part_b_keys, arms, "partB_A_target_only"
    )
    lines.extend(a_lines)
    lines.extend(b_lines)

    # Pre-registered decision rule evaluation
    a_draft = [s for s in a_sums if "error" not in s and s.get("k") is not None]
    b_draft = [s for s in b_sums if "error" not in s and s.get("k") is not None]

    lines.append("## Pre-Registered Decision Rule")
    lines.append("")

    best_b = min(b_draft, key=lambda x: x["e2e_med_ms"]) if b_draft else None
    best_a = min(a_draft, key=lambda x: x["e2e_med_ms"]) if a_draft else None

    b_best_acc = best_b["acceptance_rate"] if best_b else None
    a_k3 = next((s for s in a_draft if s["k"] == 3), None)
    a_long_tail_alive = any(
        (s["k"] >= 5)
        and (s["acceptance_rate"] is not None and s["acceptance_rate"] < 0.85)
        and (a_k3 is not None and s["e2e_med_ms"] < a_k3["e2e_med_ms"])
        for s in a_draft
    )

    if best_b is not None:
        lines.append(
            f"- **Part B (Code edits) best k:** `k* = {best_b['k']}` "
            f"(Acc = `{b_best_acc:.3f}`, MAL = `{best_b['mal']:.3f}`, med e2e = `{best_b['e2e_med_ms']:.1f} ms`)"
        )
    if best_a is not None:
        lines.append(
            f"- **Part A (JSON tool calls) best k:** `k* = {best_a['k']}` "
            f"(Acc = `{best_a['acceptance_rate']:.3f}`, MAL = `{best_a['mal']:.3f}`, med e2e = `{best_a['e2e_med_ms']:.1f} ms`)"
        )
    lines.append("")

    if b_best_acc is not None and b_best_acc <= 0.80:
        lines.append("**VERDICT: Code edits (`Acc ≤ 0.80`) become the primary Bowsprit surface.**")
    elif (
        b_best_acc is not None
        and b_best_acc > 0.90
        and best_a is not None
        and (best_a["acceptance_rate"] or 0.0) > 0.90
    ):
        lines.append(
            "**VERDICT: Both surfaces sit above 0.90 acceptance — STOP and rethink the domain before spending on training.**"
        )
    else:
        lines.append(
            "**VERDICT: Mixed/borderline zone (`0.80 < code-edit Acc ≤ 0.90` or JSON `< 0.90`) — inspect tail positions before committing.**"
        )

    if a_long_tail_alive:
        lines.append(
            "- **Secondary surface (Longer-k JSON):** ALIVE (`k ≥ 5` acceptance dropped `< 0.85` while e2e improved over `k=3`)."
        )
    else:
        lines.append(
            "- **Secondary surface (Longer-k JSON):** NOT triggered (either `k ≥ 5` acceptance stayed `≥ 0.85` or e2e did not improve over `k=3`)."
        )

    report = "\n".join(lines) + "\n"
    report_path = args.run_dir / "combined_probe_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
