from __future__ import annotations

import os
from pathlib import Path

# Official verified Hugging Face IDs (Apache 2.0, V1)
TARGET_MODEL_ID = "google/gemma-4-12B-it"
OFFICIAL_DRAFTER_ID = "google/gemma-4-12B-it-assistant"

# Modal safety guardrail: always use capstan, never synchronicity-labs
REQUIRED_MODAL_PROFILE = "capstan"
MODAL_APP_NAME = "bowsprit-gate0"
MODAL_HF_VOLUME_NAME = "bowsprit-hf-cache"
MODAL_RESULTS_VOLUME_NAME = "bowsprit-results"

# Gate 0 defaults (TECH_SPEC.md §9)
DEFAULT_K_VALUES = (1, 2, 3, 4, 5)
DEFAULT_WARMUP_REQUESTS = 20
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_EVAL_PROMPTS = 500
DEFAULT_SEED = 42

# Kill criteria thresholds (frozen per TECH_SPEC.md §9)
G0_1_TPOT_RATIO_MAX = 0.90        # B TPOT <= 0.90 * A at k*
G0_2_ACCEPTANCE_MAX = 0.85        # Official per-token acceptance at k* <= 0.85
G0_2_TARGET_MAL_MULT = 1.15       # MAL_B * 1.15 <= k* + 1
G0_3_E2E_RATIO_MAX = 0.90         # Projected cached e2e <= 0.90 * B (decode share >= 76.7%)

# Local paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def assert_capstan_modal_profile() -> None:
    """Refuse to launch Modal jobs unless the active profile is 'capstan'."""
    env_profile = os.environ.get("MODAL_PROFILE")
    if env_profile is not None:
        if env_profile != REQUIRED_MODAL_PROFILE:
            raise RuntimeError(
                f"Refusing to run: MODAL_PROFILE={env_profile!r}, "
                f"expected {REQUIRED_MODAL_PROFILE!r}."
            )
        return

    try:
        import modal.config

        active = modal.config.config.profile
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(
            f"Could not verify Modal profile; set MODAL_PROFILE={REQUIRED_MODAL_PROFILE}."
        ) from exc

    if active != REQUIRED_MODAL_PROFILE:
        raise RuntimeError(
            f"Refusing to run: active Modal profile is {active!r}, "
            f"expected {REQUIRED_MODAL_PROFILE!r}. "
            f"Prefix your command with MODAL_PROFILE={REQUIRED_MODAL_PROFILE}."
        )
