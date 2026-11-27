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
emotion_counts: Dict[str, int] = {}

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

""" # BEFORE IMPLEMENTING CHUNKS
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
) -> tuple[Optional[pd.DataFrame], Dict[str, int]]:
    """
    Load and emotion-classify a dataset in chunks.

    If sample_size is specified, select a random sample across the
    entire dataset and return the classified sample.

    If sample_size is None, classify every valid row and write
    results incrementally to output_path.

    Returns:
        A tuple containing:
            - Classified DataFrame (sampled mode) or None (full mode).
            - Dictionary of emotion label counts.
    """
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    if sample_size is not None and sample_size <= 0:
        raise ValueError("sample_size must be greater than zero")

    analyzer = choose_emotion_model(spec.emotion_profile, models)

    rng = __import__("random").Random(seed)
    sampled_rows = []
    emotion_counts: Dict[str, int] = {}

    first_chunk = True
    processed_count = 0
    text_col = None

    for chunk in pd.read_csv(spec.path, chunksize=chunksize):
        # Resolve the text column using the dataset registry.
        if text_col is None:
            text_col = (
                spec.cleaned_text_column
                if spec.cleaned_text_column in chunk.columns
                else spec.text_column
            )

            if text_col not in chunk.columns:
                log.warning(
                    "skipping %s: no text column (%r or %r) in %s",
                    spec.name,
                    spec.text_column,
                    spec.cleaned_text_column,
                    list(chunk.columns),
                )
                return None, {}

        # Remove missing and empty text records.
        chunk = chunk.dropna(subset=[text_col])
        chunk = chunk[
            chunk[text_col].astype(str).str.strip().ne("")
        ]

        if chunk.empty:
            continue

        if sample_size is not None:
            # Reservoir sampling: maintain a random sample across
            # the complete dataset without loading the full CSV.
            for row in chunk.to_dict(orient="records"):
                processed_count += 1

                if len(sampled_rows) < sample_size:
                    sampled_rows.append(row)
                else:
                    index = rng.randrange(processed_count)
                    if index < sample_size:
                        sampled_rows[index] = row

            continue

        # Full-dataset mode: classify this chunk immediately.
        try:
            processed = emotion_analysis(
                chunk.copy(),
                analyzer,
                text_col=text_col,
                multi=True,
            )
        except TypeError:
            log.warning(
                "multi-emotion failed for %s, retrying single-label",
                spec.name,
            )
            processed = emotion_analysis(
                chunk.copy(),
                analyzer,
                text_col=text_col,
                multi=False,
            )

        # Accumulate emotion counts for visualization.
        chunk_counts = processed["emotion_label"].value_counts()

        for label, count in chunk_counts.items():
            emotion_counts[label] = (
                emotion_counts.get(label, 0) + int(count)
            )

        processed_count += len(processed)

        # Write each classified chunk immediately.
        if output_path is not None:
            processed.to_csv(
                output_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )
            first_chunk = False

    # Sampled mode: classify the final reservoir sample.
    if sample_size is not None:
        if not sampled_rows:
            log.warning("no valid records found in %s", spec.name)
            return None, {}

        df = pd.DataFrame(sampled_rows)

        try:
            df = emotion_analysis(
                df,
                analyzer,
                text_col=text_col,
                multi=True,
            )
        except TypeError:
            log.warning(
                "multi-emotion failed for %s, retrying single-label",
                spec.name,
            )
            df = emotion_analysis(
                df,
                analyzer,
                text_col=text_col,
                multi=False,
            )

        emotion_counts = {
            str(label): int(count)
            for label, count in df["emotion_label"].value_counts().items()
        }

        return df, emotion_counts

    # Full-dataset mode.
    if processed_count == 0:
        log.warning("no valid records processed for %s", spec.name)
        return None, {}

    if output_path is None:
        raise ValueError(
            "output_path is required when processing the full dataset "
            "(sample_size=None)"
        )

    log.info(
        "processed %s records for %s",
        processed_count,
        spec.name,
    )

    return None, emotion_counts

""" # BEFORE IMPLEMENTING CHUNKS
def run_emotion_pipeline(
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
    dry_run: bool = False,
    chunksize: int = 50_000,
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

    # Store only emotion counts for visualization.
    # Avoid retaining full datasets when processing incrementally.
    results: Dict[str, Dict[str, int]] = {}

    for spec in specs:
        log.info("analyzing %s (%s)", spec.name, spec.path.name)

        out = runtime.output_data_dir / f"{spec.name}_with_emotions.csv"

        try:
            if sample_size is None:
                # Full dataset: classify and write chunks incrementally.
                if dry_run:
                    log.info(
                        "dry run: would process %s in chunks of %s",
                        spec.name,
                        chunksize,
                    )
                    continue

                _, emotion_counts = _process_one(
                    spec,
                    models,
                    sample_size=None,
                    seed=seed,
                    chunksize=chunksize,
                    output_path=out,
                )

                if not emotion_counts:
                    log.warning("no valid records processed for %s", spec.name)
                    continue

            else:
                # Sampled dataset: retain only the requested sample.
                df, emotion_counts = _process_one(
                    spec,
                    models,
                    sample_size=sample_size,
                    seed=seed,
                    chunksize=chunksize,
                )

                if df is None:
                    continue

                safe_write_csv(df, out, dry_run=dry_run)

            results[spec.name] = emotion_counts

            if not dry_run:
                log.info("wrote %s", out)

        except Exception:
            log.exception("emotion analysis failed for %s", spec.name)
            continue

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
        for name, counts in results.items():
            try:
                fig, ax = plt.subplots()
                pd.Series(counts).sort_values(ascending=False).plot(
                    kind="bar",
                    ax=ax,
                )

                ax.set_title(f"{name} Emotion Counts")
                ax.set_xlabel("Emotion")
                ax.set_ylabel("Count")

                out = runtime.output_vis_dir / f"{name}_emotion_counts.png"

                safe_savefig(
                    fig,
                    out,
                    dry_run=dry_run,
                    dpi=200,
                    bbox_inches="tight",
                )
                plt.close(fig)

                if not dry_run:
                    log.info("saved visualization: %s", out)

            except Exception:
                log.exception("visualization failed for %s", name)

    return 0
"""


def run_emotion_pipeline(
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
    dry_run: bool = False,
    chunksize: int = 50_000,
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

    # Store only emotion counts for visualization.
    # Avoid retaining full datasets when processing incrementally.
    results: Dict[str, Dict[str, int]] = {}

    for spec in specs:
        log.info("analyzing %s (%s)", spec.name, spec.path.name)

        out = runtime.output_data_dir / f"{spec.name}_with_emotions.csv"

        try:
            if sample_size is None:
                # Full dataset: classify and write chunks incrementally.
                if dry_run:
                    log.info(
                        "dry run: would process %s in chunks of %s",
                        spec.name,
                        chunksize,
                    )
                    continue

                _, emotion_counts = _process_one(
                    spec,
                    models,
                    sample_size=None,
                    seed=seed,
                    chunksize=chunksize,
                    output_path=out,
                )

                if not emotion_counts:
                    log.warning("no valid records processed for %s", spec.name)
                    continue

            else:
                # Sampled dataset: retain only the requested sample.
                df, emotion_counts = _process_one(
                    spec,
                    models,
                    sample_size=sample_size,
                    seed=seed,
                    chunksize=chunksize,
                )

                if df is None:
                    continue

                safe_write_csv(df, out, dry_run=dry_run)

            results[spec.name] = emotion_counts

            if not dry_run:
                log.info("wrote %s", out)

        except Exception:
            log.exception("emotion analysis failed for %s", spec.name)
            continue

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
        for name, counts in results.items():
            try:
                fig, ax = plt.subplots()
                pd.Series(counts).sort_values(ascending=False).plot(
                    kind="bar",
                    ax=ax,
                )

                ax.set_title(f"{name} Emotion Counts")
                ax.set_xlabel("Emotion")
                ax.set_ylabel("Count")

                out = runtime.output_vis_dir / f"{name}_emotion_counts.png"

                safe_savefig(
                    fig,
                    out,
                    dry_run=dry_run,
                    dpi=200,
                    bbox_inches="tight",
                )
                plt.close(fig)

                if not dry_run:
                    log.info("saved visualization: %s", out)

            except Exception:
                log.exception("visualization failed for %s", name)

    return 0
