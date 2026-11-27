### Model selection for emotion_classification.py

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable

import torch
from transformers import pipeline

# Add src/ to sys.path so utils imports resolve when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from climatelens.utils.logging_config import get_logger  # noqa: E402
from climatelens.utils.model_registry import load_registry, resolve_model_assignment

log = get_logger(__name__)


def load_models(profiles: Iterable[str]) -> Dict[str, object]:
    """
    Load each emotion model required by the datasets.

    Model IDs and revisions come from config/models.yaml.
    Models shared by multiple profiles are loaded only once.
    """
    device = 0 if torch.cuda.is_available() else -1

    registry = load_registry()
    loaded_models = {}
    profile_models = {}

    for profile in sorted(set(profiles) | {"default"}):
        model_key = resolve_model_assignment(
            task="emotion",
            dataset=profile,
            registry=registry,
        )

        if model_key not in loaded_models:
            model_config = registry["models"][model_key]

            model_id = model_config["model_id"]
            revision = model_config["revision"]
            config = model_config.get("config", {})

            log.info(
                "Loading emotion model: profile=%s, model=%s, revision=%s",
                profile,
                model_id,
                revision,
            )

            loaded_models[model_key] = pipeline(
                task=model_config["task"],
                model=model_id,
                revision=revision,
                top_k=None,
                device=device,
                model_kwargs={"use_safetensors": config.get("use_safetensors", True)},
            )

        profile_models[profile] = loaded_models[model_key]

    return profile_models


def choose_emotion_model(profile: str, models: Dict[str, object]):
    # Return the emotion model assigned to a dataset profile
    return models.get(profile, models["default"])
