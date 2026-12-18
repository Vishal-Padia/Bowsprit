from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from bowsprit.config import DATA_DIR, DEFAULT_EVAL_PROMPTS, DEFAULT_SEED


def normalize_tool(raw_tool: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a raw function spec into OpenAI / Gemma-4 tool format."""
    if not isinstance(raw_tool, dict):
        return None
    if raw_tool.get("type") == "function" and isinstance(raw_tool.get("function"), dict):
        fn = raw_tool["function"]
    else:
        fn = raw_tool

    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None

    description = str(fn.get("description") or "").strip()
    params = fn.get("parameters")
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    elif "type" not in params:
        params = {"type": "object", **params}

    return {
        "type": "function",
        "function": {
            "name": name.strip(),
            "description": description,
            "parameters": params,
        },
    }


def compute_schema_hash(tools: list[dict[str, Any]]) -> str:
    """Hash sorted (function_name, sorted_parameter_names) for disjoint splits."""
    sigs: list[tuple[str, list[str]]] = []
    for tool in tools:
        fn = tool["function"]
        props = fn.get("parameters", {}).get("properties", {})
        param_names = sorted(props.keys()) if isinstance(props, dict) else []
        sigs.append((fn["name"], param_names))
    sigs.sort()
    payload = json.dumps(sigs, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _extract_json_array(text: str) -> list[Any] | None:
    """Extract the first valid JSON array of tool specs from a system prompt."""
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("[", idx)
        if start == -1:
            return None
        try:
            obj, end = decoder.raw_decode(text, start)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                return obj
            idx = end
        except json.JSONDecodeError:
            idx = start + 1


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract consecutive top-level JSON objects (used by Glaive v2)."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        start = text.find("{", idx)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
            if isinstance(obj, dict) and "name" in obj:
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = start + 1
    return objs


def parse_toolace_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Parse a Team-ACE/ToolACE row into a normalized tool-call prompt."""
    system_text = row.get("system") or ""
    conversations = row.get("conversations") or []
    if not system_text or not conversations:
        return None

    # Require at least a user turn followed by an assistant turn
    first_user = None
    first_assistant = None
    for turn in conversations:
        role = (turn.get("from") or "").lower()
        val = (turn.get("value") or "").strip()
        if role in ("user", "human") and first_user is None and val:
            first_user = val
        elif role in ("assistant", "gpt") and first_user is not None and first_assistant is None:
            first_assistant = val
            break

    if not first_user or not first_assistant:
        return None

    # Skip examples where the assistant did NOT make a tool call (ToolACE uses "[Fn(...)]")
    if not first_assistant.startswith("["):
        return None

    raw_tools = _extract_json_array(system_text)
    if not raw_tools:
        return None

    tools = [t for t in (normalize_tool(rt) for rt in raw_tools) if t is not None]
    if not tools:
        return None

    return {
        "id": f"toolace_{idx:06d}",
        "source": "Team-ACE/ToolACE",
        "schema_hash": compute_schema_hash(tools),
        "tools": tools,
        "messages": [{"role": "user", "content": first_user}],
    }


def parse_glaive_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Parse a glaiveai/glaive-function-calling-v2 row into a normalized prompt."""
    system_text = row.get("system") or ""
    chat_text = row.get("chat") or ""
    if "FUNCTION CALL" not in chat_text or not system_text:
        return None

    user_match = re.search(r"USER:\s*(.*?)(?:\nASSISTANT:|\Z)", chat_text, flags=re.DOTALL)
    if not user_match:
        return None
    first_user = user_match.group(1).strip()
    if not first_user:
        return None

    raw_tools = _extract_json_objects(system_text)
    tools = [t for t in (normalize_tool(rt) for rt in raw_tools) if t is not None]
    if not tools:
        return None

    return {
        "id": f"glaive_{idx:06d}",
        "source": "glaiveai/glaive-function-calling-v2",
        "schema_hash": compute_schema_hash(tools),
        "tools": tools,
        "messages": [{"role": "user", "content": first_user}],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare schema-disjoint tool-call splits.")
    parser.add_argument(
        "--dataset",
        choices=("toolace", "glaive"),
        default="toolace",
        help="Source dataset (both ungated Apache 2.0).",
    )
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "toolcalls")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--eval-size", type=int, default=DEFAULT_EVAL_PROMPTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    if args.dataset == "toolace":
        ds = load_dataset("Team-ACE/ToolACE", split="train")
        parser_fn = parse_toolace_row
    else:
        ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
        parser_fn = parse_glaive_row

    records: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for idx, row in enumerate(ds):
        rec = parser_fn(row, idx)
        if rec is None:
            continue
        dedup_key = f"{rec['schema_hash']}::{rec['messages'][0]['content'].strip().lower()}"
        if dedup_key in seen_prompts:
            continue
        seen_prompts.add(dedup_key)
        records.append(rec)

    # Group by schema_hash for zero-overlap split
    by_schema: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_schema.setdefault(rec["schema_hash"], []).append(rec)

    schema_hashes = sorted(by_schema.keys())
    rng = random.Random(args.seed)
    rng.shuffle(schema_hashes)

    n_val_schemas = max(1, int(round(len(schema_hashes) * args.val_fraction)))
    val_schemas = set(schema_hashes[:n_val_schemas])
    train_schemas = set(schema_hashes[n_val_schemas:])
    assert val_schemas.isdisjoint(train_schemas), "Schema split overlap detected!"

    train_rows = [r for h in sorted(train_schemas) for r in by_schema[h]]
    val_rows = [r for h in sorted(val_schemas) for r in by_schema[h]]

    rng.shuffle(val_rows)
    gate0_eval = val_rows[: args.eval_size]

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)
    write_jsonl(args.out_dir / f"gate0_eval_{len(gate0_eval)}.jsonl", gate0_eval)

    manifest = {
        "dataset": args.dataset,
        "seed": args.seed,
        "total_parsed_deduped": len(records),
        "num_unique_schemas": len(schema_hashes),
        "train_schemas": len(train_schemas),
        "val_schemas": len(val_schemas),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "gate0_eval_rows": len(gate0_eval),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
