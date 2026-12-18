from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from bowsprit.config import assert_capstan_modal_profile
from bowsprit.data.prepare_toolcalls import compute_schema_hash, normalize_tool, parse_toolace_row
from bowsprit.gate0.analyze import compute_greedy_divergence, paired_bootstrap_ratio_ci
from bowsprit.gate0.modal_bench import parse_prometheus_spec_metrics


def test_modal_profile_guard_accepts_capstan() -> None:
    with mock.patch.dict(os.environ, {"MODAL_PROFILE": "capstan"}):
        assert_capstan_modal_profile()


def test_modal_profile_guard_rejects_synchronicity_labs() -> None:
    with mock.patch.dict(os.environ, {"MODAL_PROFILE": "synchronicity-labs"}):
        with pytest.raises(RuntimeError, match="expected 'capstan'"):
            assert_capstan_modal_profile()


def test_parse_prometheus_spec_metrics() -> None:
    sample = """
# HELP vllm:spec_decode_num_drafts Total drafts
vllm:spec_decode_num_drafts_total{engine="0",model_name="gemma4"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="gemma4"} 30.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="gemma4"} 18.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="gemma4",position="0"} 9.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="gemma4",position="1"} 6.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="gemma4",position="2"} 3.0
"""
    parsed = parse_prometheus_spec_metrics(sample)
    assert parsed["num_drafts"] == 10.0
    assert parsed["num_draft_tokens"] == 30.0
    assert parsed["num_accepted_tokens"] == 18.0
    assert parsed["accepted_per_pos"] == {0: 9.0, 1: 6.0, 2: 3.0}


def test_parse_toolace_and_schema_hash() -> None:
    tools_raw = [
        {
            "name": "get_weather",
            "description": "Fetch weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
            },
        }
    ]
    row = {
        "system": f"You have tools: {json.dumps(tools_raw)}",
        "conversations": [
            {"from": "user", "value": "Weather in Tokyo?"},
            {"from": "assistant", "value": '[get_weather(city="Tokyo")]'},
        ],
    }
    parsed = parse_toolace_row(row, 0)
    assert parsed is not None
    assert parsed["messages"] == [{"role": "user", "content": "Weather in Tokyo?"}]
    assert len(parsed["tools"]) == 1

    # Hash is invariant to parameter ordering
    t1 = normalize_tool(tools_raw[0])
    t2 = normalize_tool(
        {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"units": {"type": "string"}, "city": {"type": "string"}},
            },
        }
    )
    assert t1 is not None and t2 is not None
    assert compute_schema_hash([t1]) == compute_schema_hash([t2])


def test_greedy_divergence_and_bootstrap() -> None:
    ref = {
        "p1": {"output_token_ids": [1, 2, 3]},
        "p2": {"output_token_ids": [4, 5, 6]},
    }
    cand = {
        "p1": {"output_token_ids": [1, 2, 3]},
        "p2": {"output_token_ids": [4, 9, 6]},
    }
    div = compute_greedy_divergence(ref, cand, ["p1", "p2"])
    assert div["exact_match_rate"] == 0.5
    assert div["divergence_rate"] == 0.5
    assert div["median_first_div_pos"] == 1.0

    a = np.array([10.0, 10.0, 10.0, 10.0])
    b = np.array([8.0, 8.0, 8.0, 8.0])
    pt, lo, hi = paired_bootstrap_ratio_ci(b, a, n_resamples=500)
    assert pt == pytest.approx(0.8)
    assert lo == pytest.approx(0.8)
    assert hi == pytest.approx(0.8)
