from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

from bowsprit.config import DATA_DIR, DEFAULT_SEED

FAST_APPLY_SYSTEM = (
    "You are a fast code-edit assistant. Given an original source file and an edit instruction, "
    "output ONLY the complete updated file with the requested edit applied. "
    "Do not include explanations or markdown fences."
)


def format_fast_apply_messages(old_code: str, instruction: str) -> list[dict[str, str]]:
    user_content = (
        f"Edit instruction:\n{instruction.strip()}\n\n"
        f"Original file:\n{old_code.rstrip()}\n\n"
        "Output the complete updated file:"
    )
    return [
        {"role": "system", "content": FAST_APPLY_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fast-apply code-edit prompts.")
    parser.add_argument("--lang", default="python")
    parser.add_argument("--n-prompts", type=int, default=50)
    parser.add_argument("--min-lines", type=int, default=15)
    parser.add_argument("--max-lines", type=int, default=65)
    parser.add_argument("--out-file", type=Path, default=DATA_DIR / "code_edits" / "probe_50.jsonl")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    data_url = f"hf://datasets/bigcode/commitpackft/data/{args.lang}/data.jsonl"
    ds = load_dataset("json", data_files=data_url, split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=2000)

    records: list[dict[str, Any]] = []
    seen_repos: set[str] = set()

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

        # One prompt per repo for diversity
        if repo in seen_repos:
            continue
        seen_repos.add(repo)

        rec_id = f"codeedit_{len(records):04d}"
        repo_hash = hashlib.sha256(repo.encode("utf-8")).hexdigest()[:16]
        records.append(
            {
                "id": rec_id,
                "source": f"bigcode/commitpackft/{args.lang}",
                "repo_hash": repo_hash,
                "old_lines": len(old_lines),
                "new_lines": len(new_lines),
                "instruction": instruction,
                "messages": format_fast_apply_messages(old_code, instruction),
            }
        )
        if len(records) >= args.n_prompts:
            break

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    with args.out_file.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "out_file": str(args.out_file),
                "num_prompts": len(records),
                "unique_repos": len(seen_repos),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
