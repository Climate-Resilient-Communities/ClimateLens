"""
Emotion classification stage.

Reads the preprocessed datasets from ``runtime.processed_data_dir`` (with a
fallback to ``runtime.data_dir``), runs an emotion classifier, and
writes ``<name>_with_emotions.csv`` into ``runtime.output_data_dir``.

The model families are selected per-dataset via the ``emotion_profile`` field
in ``src/config/datasets.yaml``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd
import torch
from tqdm import tqdm
from transformers import pipeline

# Add src/ to sys.path so utils imports resolve when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from climatelens.utils.io_helpers import (  # noqa: E402
    drop_missing_then_sample,
    safe_savefig,
    safe_write_csv,
)
from climatelens.utils.logging_config import get_logger  # noqa: E402
from climatelens.utils.model_registry import load_registry, resolve_model_assignment
from climatelens.utils.runtime import load_runtime  # noqa: E402
from config.dataset_registry import DatasetSpec, discover_datasets  # noqa: E402

log = get_logger(__name__)


# =============================================================================
# Model selection
# =============================================================================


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


# =============================================================================
# Analysis
# =============================================================================


def emotion_analysis(
    df: pd.DataFrame,
    analyzer,
    text_col: Optional[str] = None,
    batch_size: int = 128,
    multi: bool = False,
) -> pd.DataFrame:
    """Run emotion classification and attach label/proba (and top-3 if ``multi``)."""
    if text_col is None:
        text_col = next((c for c in ("body", "text") if c in df.columns), None)
        if text_col is None:
            raise ValueError("no valid text column found for emotion analysis")

    texts = df[text_col].tolist()
    labels, confs, all_emotions = [], [], []
    for i in tqdm(range(0, len(texts), batch_size), desc="emotion"):
        batch = texts[i : i + batch_size]
        results = analyzer(batch, padding=True, truncation=True, max_length=512)

        if multi:
            for emotion_list in results:
                top_k = sorted(emotion_list, key=lambda x: x["score"], reverse=True)[:3]
                labels.append(top_k[0]["label"])
                confs.append(top_k[0]["score"])
                all_emotions.append(top_k)
        else:
            for r in results:
                labels.append(r["label"])
                confs.append(r["score"])

    df["emotion_label"] = labels
    df["emotion_proba"] = confs
    if multi:
        df["all_emotions"] = all_emotions
        df["top3_emotions"] = df["all_emotions"].apply(
            lambda lst: ", ".join(f"{x['label']} ({x['score']:.2f})" for x in lst)
        )

    return df


# =============================================================================
# Pipeline
# =============================================================================

CHUNK_SIZE = 50_000

def _pick_source_dir(runtime) -> Path:
    """Prefer preprocessed data; fall back to raw with a warning."""
    processed = runtime.processed_data_dir
    if any(processed.glob("*.csv")):
        return processed
    log.warning(
        "no CSVs in %s; falling back to %s. Did you run data_preprocessing.py first?",
        processed,
        runtime.data_dir,
    )
    return runtime.data_dir

"""
def _process_one(
    spec: DatasetSpec,
    models: Dict[str, object],
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
) -> Optional[pd.DataFrame]:
    # Load, emotion-classify, and return a single dataset.
    df = pd.read_csv(spec.path)
    text_col = (
        spec.cleaned_text_column if spec.cleaned_text_column in df.columns else spec.text_column
    )
    if text_col not in df.columns:
        log.warning(
            "skipping %s: no text column (%r or %r) in %s",
            spec.name,
            spec.text_column,
            spec.cleaned_text_column,
            list(df.columns),
        )
        return None

    df = drop_missing_then_sample(df, text_col=text_col, n=sample_size, seed=seed)
    analyzer = choose_emotion_model(spec.emotion_profile, models)

    try:
        return emotion_analysis(df, analyzer, text_col=text_col, multi=True)
    except TypeError:
        log.warning("multi-emotion failed for %s, retrying single-label", spec.name)
        return emotion_analysis(df, analyzer, text_col=text_col, multi=False)
"""


def _process_one(
    spec: DatasetSpec,
    models: Dict[str, object],
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
    chunksize: int = 50_000,
    output_path: Optional[Path] = None,
) -> Optional[pd.DataFrame]:
    """
    Read, emotion-classify, and optionally write a dataset in chunks.

    When sample_size is specified, a random sample is selected across
    the complete dataset. Otherwise, every row is processed.
    """
    analyzer = choose_emotion_model(spec.emotion_profile, models)

    rng = __import__("random").Random(seed)
    sampled_chunks = []
    seen = 0
    first_chunk = True
    processed_count = 0

    for chunk in pd.read_csv(spec.path, chunksize=chunksize):
        text_col = (
            spec.cleaned_text_column
            if spec.cleaned_text_column in chunk.columns
            else spec.text_column
        )

        if text_col not in chunk.columns:
            log.warning(
                "skipping %s: no text column (%r or %r)",
                spec.name,
                spec.text_column,
                spec.cleaned_text_column,
            )
            return None

        chunk = chunk.dropna(subset=[text_col])
        chunk = chunk[chunk[text_col].astype(str).str.strip().ne("")]

        if sample_size is not None:
            # Reservoir sampling across chunks.
            for row in chunk.to_dict(orient="records"):
                seen += 1
                if len(sampled_chunks) < sample_size:
                    sampled_chunks.append(row)
                else:
                    index = rng.randrange(seen)
                    if index < sample_size:
                        sampled_chunks[index] = row
        else:
            try:
                processed = emotion_analysis(
                    chunk.copy(), analyzer, text_col=text_col, multi=True
                )
            except TypeError:
                log.warning(
                    "multi-emotion failed for %s, retrying single-label",
                    spec.name,
                )
                processed = emotion_analysis(
                    chunk.copy(), analyzer, text_col=text_col, multi=False
                )

            if output_path is not None:
                processed.to_csv(
                    output_path,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False,
                )
                first_chunk = False
            else:
                sampled_chunks.append(processed)
            processed_count += len(processed)

    if sample_size is not None:
        if not sampled_chunks:
            return None

        df = pd.DataFrame(sampled_chunks)
        text_col = (
            spec.cleaned_text_column
            if spec.cleaned_text_column in df.columns
            else spec.text_column
        )

        try:
            return emotion_analysis(
                df, analyzer, text_col=text_col, multi=True
            )
        except TypeError:
            log.warning(
                "multi-emotion failed for %s, retrying single-label",
                spec.name,
            )
            return emotion_analysis(
                df, analyzer, text_col=text_col, multi=False
            )

    if output_path is not None:
        log.info("processed %s rows for %s", processed_count, spec.name)
        return None

    if sampled_chunks:
        return pd.concat(sampled_chunks, ignore_index=True)

    return None

def run_emotion_pipeline(
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
    dry_run: bool = False,
) -> int:
    runtime = load_runtime(ensure_dirs=not dry_run)
    log.info("emotion classification starting")
    log.info("paths:\n%s", runtime.describe())

    source_dir = _pick_source_dir(runtime)
    specs = discover_datasets(source_dir)
    if not specs:
        log.error("no datasets matched the registry in %s", source_dir)
        return 1

    models = load_models(profiles=[s.emotion_profile for s in specs])

    results: Dict[str, pd.DataFrame] = {}
    for spec in specs:
        log.info("analyzing %s (%s)", spec.name, spec.path.name)
        try:
            df = _process_one(spec, models, sample_size=sample_size, seed=seed)
        except Exception:
            log.exception("emotion analysis failed for %s", spec.name)
            continue
        if df is None:
            continue

        results[spec.name] = df
        out = runtime.output_data_dir / f"{spec.name}_with_emotions.csv"
        safe_write_csv(df, out, dry_run=dry_run)
        if not dry_run:
            log.info("wrote %s", out)

    if not results:
        log.error("no datasets produced emotion output")
        return 1

    # Lightweight visual summary per dataset.
    if not dry_run:
        runtime.output_vis_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        log.warning("matplotlib not installed; skipping emotion count plots")

    if plt is not None:
        for name, df in results.items():
            try:
                fig = df["emotion_label"].value_counts().plot(kind="bar").get_figure()
                out = runtime.output_vis_dir / f"{name}_emotion_counts.png"
                safe_savefig(fig, out, dry_run=dry_run, dpi=200, bbox_inches="tight")
                fig.clf()
                if not dry_run:
                    log.info("saved visualization: %s", out)
            except Exception:
                log.exception("visualization failed for %s", name)
    return 0
