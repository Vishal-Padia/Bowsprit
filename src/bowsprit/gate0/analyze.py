from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from bowsprit.config import (
    G0_1_TPOT_RATIO_MAX,
    G0_2_ACCEPTANCE_MAX,
    G0_2_TARGET_MAL_MULT,
    G0_3_E2E_RATIO_MAX,
)


def paired_bootstrap_ratio_ci(
    b_vals: np.ndarray,
    a_vals: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_ratio_of_medians, ci_low, ci_high) via paired bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(a_vals)
    point = float(np.median(b_vals) / np.median(a_vals))
    if n < 2:
        return point, point, point

    idx = rng.integers(0, n, size=(n_resamples, n))
    b_meds = np.median(b_vals[idx], axis=1)
    a_meds = np.median(a_vals[idx], axis=1)
    ratios = b_meds / np.where(a_meds > 0, a_meds, np.nan)
    lo, hi = np.nanpercentile(ratios, [2.5, 97.5])
    return point, float(lo), float(hi)


def compute_greedy_divergence(
    ref_records: dict[str, dict[str, Any]],
    cand_records: dict[str, dict[str, Any]],
    shared_ids: list[str],
) -> dict[str, Any]:
    """Compare greedy token IDs against Arm A (target-only)."""
    exact = 0
    first_div_positions: list[int] = []

    for pid in shared_ids:
        a_toks = ref_records[pid].get("output_token_ids") or []
        b_toks = cand_records[pid].get("output_token_ids") or []
        if a_toks == b_toks:
            exact += 1
            continue
        pos = 0
        for ta, tb in zip(a_toks, b_toks):
            if ta != tb:
                break
            pos += 1
        first_div_positions.append(pos)

    n = len(shared_ids)
    exact_rate = exact / n if n else 0.0
    div_rate = 1.0 - exact_rate
    med_pos = float(np.median(first_div_positions)) if first_div_positions else None
    return {
        "exact_match_rate": exact_rate,
        "divergence_rate": div_rate,
        "num_diverged": len(first_div_positions),
        "median_first_div_pos": med_pos,
    }


def summarize_arm(
    arm_data: dict[str, Any],
    ref_by_id: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    recs = arm_data["records"]
    by_id = {r["id"]: r for r in recs}
    shared_ids = sorted(set(by_id) & set(ref_by_id)) if ref_by_id else sorted(by_id)

    ttft = np.array([by_id[i]["ttft_s"] for i in shared_ids], dtype=float)
    decode = np.array([by_id[i]["decode_s"] for i in shared_ids], dtype=float)
    e2e = np.array([by_id[i]["e2e_s"] for i in shared_ids], dtype=float)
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

    # Skeptic's Amdahl projection: +15% MAL -> decode / 1.15, non-decode unchanged
    non_decode = e2e - decode
    proj_e2e = non_decode + (decode / G0_2_TARGET_MAL_MULT)
    proj_e2e_ratio = float(np.median(proj_e2e) / np.median(e2e)) if len(e2e) else 1.0
    decode_share = float(np.sum(decode) / np.sum(e2e)) if float(np.sum(e2e)) > 0 else 0.0

    summary: dict[str, Any] = {
        "arm_name": arm_data["meta"]["arm_name"],
        "speculative_k": arm_data["meta"]["speculative_k"],
        "mode": arm_data["meta"]["prefix_cache_mode"],
        "n": len(shared_ids),
        "median_completion_tokens": float(np.median(comp_toks)) if len(comp_toks) else 0.0,
        "ttft_med_ms": float(np.median(ttft) * 1000.0),
        "ttft_p90_ms": float(np.percentile(ttft, 90) * 1000.0),
        "tpot_med_ms": float(np.median(tpot) * 1000.0) if len(tpot) else float("nan"),
        "tpot_p90_ms": float(np.percentile(tpot, 90) * 1000.0) if len(tpot) else float("nan"),
        "e2e_med_ms": float(np.median(e2e) * 1000.0),
        "e2e_p90_ms": float(np.percentile(e2e, 90) * 1000.0),
        "decode_share": decode_share,
        "mal": mal,
        "acceptance_rate": acc_rate,
        "alpha_per_pos": alpha_per_pos,
        "projected_e2e_ratio_at_15pct_mal": proj_e2e_ratio,
    }

    if ref_by_id is not None:
        valid_ids = [
            i
            for i in shared_ids
            if by_id[i]["tpot_s"] is not None and ref_by_id[i]["tpot_s"] is not None
        ]
        b_tpot = np.array([by_id[i]["tpot_s"] for i in valid_ids], dtype=float)
        a_tpot = np.array([ref_by_id[i]["tpot_s"] for i in valid_ids], dtype=float)
        b_e2e = np.array([by_id[i]["e2e_s"] for i in shared_ids], dtype=float)
        a_e2e = np.array([ref_by_id[i]["e2e_s"] for i in shared_ids], dtype=float)

        summary["tpot_ratio_vs_A"] = paired_bootstrap_ratio_ci(b_tpot, a_tpot)
        summary["e2e_ratio_vs_A"] = paired_bootstrap_ratio_ci(b_e2e, a_e2e)
        summary["divergence"] = compute_greedy_divergence(ref_by_id, by_id, shared_ids)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Gate 0 benchmark outputs.")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    files = sorted(args.run_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON result files found in {args.run_dir}")

    by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        if "meta" not in data or "records" not in data:
            continue
        mode = data["meta"]["prefix_cache_mode"]
        arm = data["meta"]["arm_name"]
        by_mode.setdefault(mode, {})[arm] = data

    lines: list[str] = [f"# Gate 0 Analysis Report (`{args.run_dir.name}`)", ""]

    primary_mode = "cached" if "cached" in by_mode else sorted(by_mode.keys())[0]
    k_star_summary: dict[str, Any] | None = None
    k_star_uncached: dict[str, Any] | None = None

    for mode in sorted(by_mode.keys()):
        arms = by_mode[mode]
        ref_arm = arms.get("A_target_only")
        ref_by_id = {r["id"]: r for r in ref_arm["records"]} if ref_arm else None

        lines.append(f"## Mode: `{mode}`")
        lines.append("")
        lines.append(
            "| Arm | k | n | MAL | Acc | TPOT med (ms) | TPOT vs A (95% CI) | "
            "e2e med (ms) | Decode share | Proj e2e (+15% MAL) | Greedy div |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")

        arm_order = sorted(
            arms.keys(),
            key=lambda name: (0 if name.startswith("A_") else 1, int(m.group(1)) if (m := re.search(r"k(\d+)", name)) else 0),
        )
        mode_b_summaries: list[dict[str, Any]] = []

        for arm_name in arm_order:
            s = summarize_arm(arms[arm_name], None if arm_name == "A_target_only" else ref_by_id)
            if s["speculative_k"] is not None:
                mode_b_summaries.append(s)

            mal_str = f"{s['mal']:.3f}" if s["mal"] is not None else "—"
            acc_str = f"{s['acceptance_rate']:.3f}" if s["acceptance_rate"] is not None else "—"
            if "tpot_ratio_vs_A" in s:
                pt, lo, hi = s["tpot_ratio_vs_A"]
                tpot_vs_a = f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"
            else:
                tpot_vs_a = "1.000 (ref)"
            div_str = (
                f"{s['divergence']['divergence_rate'] * 100:.2f}%"
                if "divergence" in s
                else "0.00%"
            )

            lines.append(
                f"| `{arm_name}` | {s['speculative_k'] or '—'} | {s['n']} | {mal_str} | {acc_str} | "
                f"{s['tpot_med_ms']:.2f} | {tpot_vs_a} | {s['e2e_med_ms']:.1f} | "
                f"{s['decode_share'] * 100:.1f}% | {s['projected_e2e_ratio_at_15pct_mal']:.3f}× | {div_str} |"
            )

        lines.append("")

        if mode_b_summaries:
            best_b = min(mode_b_summaries, key=lambda x: x["tpot_med_ms"])
            if mode == primary_mode:
                k_star_summary = best_b
            if mode == "uncached":
                k_star_uncached = best_b

            # Per-position acceptance breakdown at best k
            alpha_str = ", ".join(
                f"α_{p + 1}={v:.3f}" for p, v in sorted(best_b["alpha_per_pos"].items())
            )
            lines.append(
                f"**Best k in `{mode}` mode:** `k* = {best_b['speculative_k']}` "
                f"(TPOT = {best_b['tpot_med_ms']:.2f} ms, MAL = {best_b['mal']:.3f}; {alpha_str})"
            )
            lines.append("")

    # Frozen Gate 0 kill criteria checks (TECH_SPEC.md §9)
    if k_star_summary is not None and "tpot_ratio_vs_A" in k_star_summary:
        k_star = int(k_star_summary["speculative_k"])
        tpot_ratio = k_star_summary["tpot_ratio_vs_A"][0]
        acc = k_star_summary["acceptance_rate"] or 0.0
        mal_b = k_star_summary["mal"] or 1.0
        proj_cached = k_star_summary["projected_e2e_ratio_at_15pct_mal"]

        g0_1_pass = tpot_ratio <= G0_1_TPOT_RATIO_MAX
        g0_2_pass = (acc <= G0_2_ACCEPTANCE_MAX) and (mal_b * G0_2_TARGET_MAL_MULT <= k_star + 1)
        g0_3_pass = proj_cached <= G0_3_E2E_RATIO_MAX

        lines.append(f"## Gate 0 Kill Criteria (at `k* = {k_star}`, primary mode `{primary_mode}`)")
        lines.append("")
        lines.append("| Check | Rule | Observed | Verdict |")
        lines.append("|---|---|---|---|")
        lines.append(
            f"| **G0-1** | `B TPOT ≤ {G0_1_TPOT_RATIO_MAX:.2f} × A` | `{tpot_ratio:.3f} × A` | "
            f"**{'PASS' if g0_1_pass else 'FAIL (KILL TRAINING)'}** |"
        )
        lines.append(
            f"| **G0-2** | `Acc ≤ {G0_2_ACCEPTANCE_MAX:.2f}` & `MAL × 1.15 ≤ {k_star + 1}` | "
            f"`Acc = {acc:.3f}`, `1.15 × MAL = {mal_b * G0_2_TARGET_MAL_MULT:.3f}` | "
            f"**{'PASS' if g0_2_pass else 'FAIL (KILL TRAINING)'}** |"
        )
        lines.append(
            f"| **G0-3** | Projected `{primary_mode}` e2e ≤ `{G0_3_E2E_RATIO_MAX:.2f} × B` (decode ≥ 76.7%) | "
            f"`{proj_cached:.3f} × B` (decode {k_star_summary['decode_share'] * 100:.1f}%) | "
            f"**{'PASS (keep H4)' if g0_3_pass else 'DROP H4 FROM HEADLINE (not a kill)'}** |"
        )
        if k_star_uncached is not None:
            lines.append(
                f"| **H6 (info)** | Projected `uncached` e2e (reported only) | "
                f"`{k_star_uncached['projected_e2e_ratio_at_15pct_mal']:.3f} × B` "
                f"(decode {k_star_uncached['decode_share'] * 100:.1f}%) | Info only |"
            )

        lines.append("")
        if g0_1_pass and g0_2_pass:
            lines.append("**Overall Gate 0 Verdict: PASS — proceed to Gate 0b (reload round-trip).**")
        else:
            lines.append(
                "**Overall Gate 0 Verdict: KILL TRAINING — publish Gate 0 measurement note.**"
            )

    report = "\n".join(lines) + "\n"
    report_path = args.run_dir / "gate0_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
