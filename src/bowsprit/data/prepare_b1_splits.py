from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

from bowsprit.config import DATA_DIR, DEFAULT_SEED
from bowsprit.gate0.b1_probe import DIFF_ONLY_SYSTEM


def format_diff_only_messages(old_code: str, instruction: str) -> list[dict[str, str]]:
    user_content = (
        f"Edit instruction:\n{instruction.strip()}\n\n"
        f"Original file:\n{old_code.rstrip()}\n\n"
        "Output ONLY the unified diff:"
    )
    return [
        {"role": "system", "content": DIFF_ONLY_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare repo-disjoint B1 diff-only train/val splits.")
    parser.add_argument("--lang", default="python")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-extra-size", type=int, default=50)
    parser.add_argument("--min-lines", type=int, default=15)
    parser.add_argument("--max-lines", type=int, default=65)
    parser.add_argument("--probe-file", type=Path, default=DATA_DIR / "code_edits" / "probe_50.jsonl")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "code_edits_b1")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    # Load existing probe_50 repos so train has ZERO repo overlap with held-out eval
    heldout_repos: set[str] = set()
    val_records: list[dict[str, Any]] = []
    if args.probe_file.exists():
        for line in args.probe_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            heldout_repos.add(row["repo_hash"])
            # Convert probe_50 row into B1 diff-only message format
            user_text = row["messages"][-1]["content"]
            marker = "Original file:\n"
            end_marker = "\n\nOutput the complete updated file:"
            s = user_text.find(marker) + len(marker)
            e = user_text.find(end_marker, s)
            old_code = user_text[s:e] if e != -1 else user_text[s:]
            val_records.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "repo_hash": row["repo_hash"],
                    "instruction": row["instruction"],
                    "old_code": old_code,
                    "messages": format_diff_only_messages(old_code, row["instruction"]),
                }
            )

    data_url = f"hf://datasets/bigcode/commitpackft/data/{args.lang}/data.jsonl"
    ds = load_dataset("json", data_files=data_url, split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed + 7, buffer_size=5000)

    train_records: list[dict[str, Any]] = []
    train_repos: set[str] = set()
    seen_prompt_hashes: set[str] = set()

    for idx, row in enumerate(ds):
        old_code = (row.get("old_contents") or "").strip()
        new_code = (row.get("new_contents") or "").strip()
        instruction = (row.get("subject") or row.get("message") or "").strip()
        repo = str(row.get("repos") or row.get("repo") or f"repo_{idx}")

        if not old_code or not new_code or not instruction or old_code == new_code:
            continue
        if len(instruction) < 12 or len(instruction) > 250:
            continue

        old_lines = old_code.splitlines()
        new_lines = new_code.splitlines()
        if not (args.min_lines <= len(old_lines) <= args.max_lines):
            continue
        if not (args.min_lines <= len(new_lines) <= args.max_lines + 20):
            continue
        if len(old_code) > 2600 or len(new_code) > 3000:
            continue

        repo_hash = hashlib.sha256(repo.encode("utf-8")).hexdigest()[:16]
        prompt_hash = hashlib.sha256(f"{instruction}\n{old_code}".encode("utf-8")).hexdigest()[:16]
        if prompt_hash in seen_prompt_hashes:
            continue
        seen_prompt_hashes.add(prompt_hash)

        # First top up val_records with unseen repos (1 prompt per repo)
        if len(val_records) < 50 + args.val_extra_size:
            if repo_hash in heldout_repos or repo_hash in train_repos:
                continue
            heldout_repos.add(repo_hash)
            val_records.append(
                {
                    "id": f"b1_val_{len(val_records):04d}",
                    "source": f"bigcode/commitpackft/{args.lang}",
                    "repo_hash": repo_hash,
                    "instruction": instruction,
                    "old_code": old_code,
                    "messages": format_diff_only_messages(old_code, instruction),
                }
            )
            continue

        # Never put any held-out repo into train
        if repo_hash in heldout_repos:
            continue
        train_repos.add(repo_hash)
        train_records.append(
            {
                "id": f"b1_train_{len(train_records):05d}",
                "source": f"bigcode/commitpackft/{args.lang}",
                "repo_hash": repo_hash,
                "instruction": instruction,
                "old_code": old_code,
                "messages": format_diff_only_messages(old_code, instruction),
            }
        )
        if len(train_records) >= args.train_size:
            break

    assert heldout_repos.isdisjoint(train_repos), "Repo contamination detected between train and val!"

    write_jsonl(args.out_dir / "train_prompts.jsonl", train_records)
    write_jsonl(args.out_dir / "val_prompts.jsonl", val_records)
    manifest = {
        "lang": args.lang,
        "train_prompts": len(train_records),
        "val_prompts": len(val_records),
        "train_unique_repos": len(train_repos),
        "val_unique_repos": len(heldout_repos),
        "repo_overlap": len(heldout_repos & train_repos),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
