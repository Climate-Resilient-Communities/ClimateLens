### Main emotion classification pipeline.

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import random

from climatelens.utils.checkpointing import (
    clear_checkpoint,
    get_checkpoint_path,
    load_checkpoint,
    restore_output,
    save_checkpoint,
)

from climatelens.emotion_classification.inference import emotion_analysis
from climatelens.emotion_classification.model_loader import choose_emotion_model, load_models
from climatelens.utils.io_helpers import (  # noqa: E402
    safe_savefig,
    safe_write_csv,
)
from climatelens.utils.logging_config import get_logger  # noqa: E402
from climatelens.utils.runtime import load_runtime  # noqa: E402
from config.dataset_registry import DatasetSpec, discover_datasets  # noqa: E402

log = get_logger(__name__)

# Add src/ to sys.path so utils imports resolve when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))  # not sure if this is still needed...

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



def _process_one(
    spec: DatasetSpec,
    models: Dict[str, object],
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
    chunksize: int = 50_000,
    output_path: Optional[Path] = None,
    checkpoint_every: int = 1,
) -> tuple[Optional[pd.DataFrame], Dict[str, int]]:
    """
    Load and emotion-classify a dataset in chunks.

    Sample mode:
        Select a random sample across the entire dataset and
        return the classified sample.

    Full-dataset mode:
        Classify every valid row, write results incrementally,
        and save checkpoints so interrupted jobs can resume.
    """
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    if sample_size is not None and sample_size <= 0:
        raise ValueError("sample_size must be greater than zero")

    if sample_size is None:
        if output_path is None:
            raise ValueError(
                "output_path is required when processing the full dataset"
            )

        if checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be greater than zero")

    analyzer = choose_emotion_model(spec.emotion_profile, models)

    rng = random.Random(seed)
    sampled_rows = []
    emotion_counts: Dict[str, int] = {}

    processed_count = 0
    text_col = None

    # Checkpoint state is only used in full-dataset mode.
    checkpoint_path = None
    resume_row = 0
    chunks_since_checkpoint = 0

    if sample_size is None:
        checkpoint_path = get_checkpoint_path(output_path)

        checkpoint = load_checkpoint(
            checkpoint_path,
            spec.path,
            chunksize,
        )

        if checkpoint is not None:
            resume_row = int(checkpoint["next_source_row"])
            emotion_counts = {
                str(label): int(count)
                for label, count in checkpoint["emotion_counts"].items()
            }

            processed_count = sum(emotion_counts.values())

            restore_output(
                output_path,
                int(checkpoint["output_size"]),
            )

            log.info(
                "resuming %s from source row %s",
                spec.name,
                resume_row,
            )

        else:
            # Start fresh rather than appending to an old output file.
            restore_output(output_path, 0)

    source_rows_seen = 0

    for raw_chunk in pd.read_csv(spec.path, chunksize=chunksize):
        # Track source rows before filtering missing text.
        chunk_start = source_rows_seen
        source_rows_seen += len(raw_chunk)

        # Resume by skipping source rows already covered by
        # the last saved checkpoint.
        if sample_size is None:
            if source_rows_seen <= resume_row:
                continue

            if chunk_start < resume_row:
                rows_to_skip = resume_row - chunk_start
                raw_chunk = raw_chunk.iloc[rows_to_skip:].copy()

        chunk = raw_chunk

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
            # Even chunks without valid text must count toward source progress.
            if sample_size is None:
                chunks_since_checkpoint += 1

                if chunks_since_checkpoint >= checkpoint_every:
                    save_checkpoint(
                        checkpoint_path,
                        spec.path,
                        chunksize,
                        source_rows_seen,
                        output_path.stat().st_size if output_path.exists() else 0,
                        emotion_counts,
                    )
                    chunks_since_checkpoint = 0

            continue

        # Sample mode: reservoir sampling across the entire dataset.
        if sample_size is not None:
            for row in chunk.to_dict(orient="records"):
                processed_count += 1

                if len(sampled_rows) < sample_size:
                    sampled_rows.append(row)
                else:
                    index = rng.randrange(processed_count)

                    if index < sample_size:
                        sampled_rows[index] = row

            continue

        # Full-dataset mode: classify this chunk.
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

        # Accumulate emotion counts.
        chunk_counts = processed["emotion_label"].value_counts()

        for label, count in chunk_counts.items():
            emotion_counts[label] = (
                emotion_counts.get(label, 0) + int(count)
            )

        processed_count += len(processed)

        # Write the classified chunk.
        output_exists = (
            output_path.exists() and output_path.stat().st_size > 0
        )

        processed.to_csv(
            output_path,
            mode="a" if output_exists else "w",
            header=not output_exists,
            index=False,
        )

        chunks_since_checkpoint += 1

        # Save progress after the configured number of chunks.
        if chunks_since_checkpoint >= checkpoint_every:
            save_checkpoint(
                checkpoint_path,
                spec.path,
                chunksize,
                source_rows_seen,
                output_path.stat().st_size,
                emotion_counts,
            )
            chunks_since_checkpoint = 0

    # Sample mode: classify the final reservoir sample.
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

    # Save any remaining progress, including the final partial interval.
    save_checkpoint(
        checkpoint_path,
        spec.path,
        chunksize,
        source_rows_seen,
        output_path.stat().st_size if output_path.exists() else 0,
        emotion_counts,
    )

    # Processing completed successfully. Remove the checkpoint.
    clear_checkpoint(checkpoint_path)

    if processed_count == 0:
        log.warning("no valid records processed for %s", spec.name)
        return None, {}

    log.info(
        "processed %s records for %s",
        processed_count,
        spec.name,
    )

    return None, emotion_counts


def run_emotion_pipeline(
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
    dry_run: bool = False,
    chunksize: int = 50_000,
    checkpoint_every: int = 1,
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
                    checkpoint_every=checkpoint_every,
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
