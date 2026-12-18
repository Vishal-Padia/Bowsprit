from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bowsprit.gate0.analyze import paired_bootstrap_ratio_ci
from bowsprit.gate0.analyze_b1_probe import summarize_arm

GATE0C_MAL_GAIN_THRESHOLD = 1.07  # TECH_SPEC.md §9: C MAL >= 1.07 * B MAL


def paired_bootstrap_mal_ratio(
    c_records: dict[str, dict[str, Any]],
    b_records: dict[str, dict[str, Any]],
    shared_ids: list[str],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    c_drafts = np.array([float(c_records[i].get("num_drafts") or 0.0) for i in shared_ids])
    c_acc = np.array([float(c_records[i].get("num_accepted_tokens") or 0.0) for i in shared_ids])
    b_drafts = np.array([float(b_records[i].get("num_drafts") or 0.0) for i in shared_ids])
    b_acc = np.array([float(b_records[i].get("num_accepted_tokens") or 0.0) for i in shared_ids])

    mal_c = 1.0 + float(c_acc.sum() / c_drafts.sum())
    mal_b = 1.0 + float(b_acc.sum() / b_drafts.sum())
    point = mal_c / mal_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(shared_ids), size=(n_resamples, len(shared_ids)))
    mc = 1.0 + (c_acc[idx].sum(axis=1) / np.maximum(c_drafts[idx].sum(axis=1), 1.0))
    mb = 1.0 + (b_acc[idx].sum(axis=1) / np.maximum(b_drafts[idx].sum(axis=1), 1.0))
    lo, hi = np.percentile(mc / mb, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Gate 0c SFT-KD headroom probe.")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    arms: dict[str, dict[str, Any]] = {}
    for key in ("A_target_only", "B_official_k7", "C_sftkd_k7"):
        fp = args.run_dir / f"{key}.json"
        if fp.exists():
            arms[key] = json.loads(fp.read_text(encoding="utf-8"))

    ref_by_id = (
        {r["id"]: r for r in arms["A_target_only"]["records"]}
        if "A_target_only" in arms
        else None
    )

    train_meta = (
        json.loads((args.run_dir / "train_summary.json").read_text(encoding="utf-8"))
        if (args.run_dir / "train_summary.json").exists()
        else {}
    )

    lines = [
        f"# Gate 0c Report (`{args.run_dir.name}`)",
        "",
    ]
    if train_meta:
        lines.append(
            f"**Training:** {train_meta.get('num_examples')} examples × {train_meta.get('epochs')} epochs, "
            f"`drafter_num_steps={train_meta.get('drafter_num_steps')}`, "
            f"`{train_meta.get('train_gpu_hours')} A100-h` ({train_meta.get('opt_steps')} opt steps)"
        )
        lines.append("")

    lines.append(
        "| Arm | k | n | MAL | Acc (overall) | Per-tok p (copied) | Per-tok p (changed) | "
        "Med TPOT (ms) | Med e2e (ms) | Greedy div vs A |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    sums: dict[str, dict[str, Any]] = {}
    for key in ("A_target_only", "B_official_k7", "C_sftkd_k7"):
        if key not in arms:
            continue
        s = summarize_arm(arms[key], None if key == "A_target_only" else ref_by_id)
        sums[key] = s
        fmt = lambda v: f"{v:.3f}" if v is not None else "—"
        lines.append(
            f"| `{key}` | {s['k'] or '—'} | {s['n']} | {fmt(s['mal'])} | {fmt(s['acceptance_rate'])} | "
            f"{fmt(s['copied_acc'])} | **{fmt(s['changed_acc'])}** | "
            f"{s['tpot_med_ms']:.2f} | {s['e2e_med_ms']:.1f} | "
            f"{s['divergence_rate'] * 100:.1f}% ({s['num_diverged']}/{s['n']}) |"
        )

    lines.append("")
    lines.append("**Per-position acceptance (`α_1 .. α_k`):**")
    for key in ("B_official_k7", "C_sftkd_k7"):
        if key in sums and sums[key].get("alpha_per_pos"):
            alpha_str = ", ".join(
                f"α_{p + 1}={v:.3f}" for p, v in sorted(sums[key]["alpha_per_pos"].items())
            )
            lines.append(f"- `{key}`: {alpha_str}")
    lines.append("")

    if "B_official_k7" in arms and "C_sftkd_k7" in arms:
        b_map = {r["id"]: r for r in arms["B_official_k7"]["records"]}
        c_map = {r["id"]: r for r in arms["C_sftkd_k7"]["records"]}
        shared = sorted(set(b_map) & set(c_map))

        mal_ratio, mal_lo, mal_hi = paired_bootstrap_mal_ratio(c_map, b_map, shared)
        b_tpot = np.array([b_map[i]["tpot_s"] for i in shared if b_map[i]["tpot_s"] and c_map[i]["tpot_s"]])
        c_tpot = np.array([c_map[i]["tpot_s"] for i in shared if b_map[i]["tpot_s"] and c_map[i]["tpot_s"]])
        tpot_ratio, tpot_lo, tpot_hi = paired_bootstrap_ratio_ci(c_tpot, b_tpot)

        b_e2e = np.array([b_map[i]["e2e_s"] for i in shared])
        c_e2e = np.array([c_map[i]["e2e_s"] for i in shared])
        e2e_ratio, e2e_lo, e2e_hi = paired_bootstrap_ratio_ci(c_e2e, b_e2e)

        passed = mal_ratio >= GATE0C_MAL_GAIN_THRESHOLD
        lines.append("## Gate 0c Paired Comparison (`C_sftkd_k7` vs `B_official_k7`)")
        lines.append("")
        lines.append(f"- **MAL ratio (C / B):** `{mal_ratio:.4f}×` (**{(mal_ratio - 1.0) * 100:+.2f}%**), 95% CI `[{mal_lo:.4f}, {mal_hi:.4f}]`")
        lines.append(f"- **TPOT ratio (C / B):** `{tpot_ratio:.4f}×` (**{(tpot_ratio - 1.0) * 100:+.2f}%**), 95% CI `[{tpot_lo:.4f}, {tpot_hi:.4f}]`")
        lines.append(f"- **e2e ratio (C / B):** `{e2e_ratio:.4f}×` (**{(e2e_ratio - 1.0) * 100:+.2f}%**), 95% CI `[{e2e_lo:.4f}, {e2e_hi:.4f}]`")
        lines.append("")
        lines.append(
            f"**Gate 0c Verdict (threshold ≥ +7.0% MAL): "
            f"{'PASS — proceed to Arm C vs Arm D (Draft-OPD)' if passed else 'FAIL — stop training & publish measurement note'}**"
        )

    report = "\n".join(lines) + "\n"
    report_path = args.run_dir / "gate0c_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
