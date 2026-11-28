### Utilities for saving and restoring progress in long-running pipelines.

import json
from pathlib import Path
from typing import Any, Dict, Optional


def get_checkpoint_path(output_path: Path) -> Path:
    # Return the checkpoint path associated with an output file.
    return output_path.with_name(
        f"{output_path.stem}.checkpoint.json"
    )


def get_source_metadata(source_path: Path) -> Dict[str, Any]:
    # Capture metadata used to verify that the source file has not changed.
    source_path = source_path.resolve()
    stat = source_path.stat()

    return {
        "source_path": str(source_path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
    }


def load_checkpoint(
    checkpoint_path: Path,
    source_path: Path,
    chunksize: int,
) -> Optional[Dict[str, Any]]:
    """
    Load a checkpoint if one exists.

    Raises:
        ValueError: If the source file or chunk size has changed.
    """
    if not checkpoint_path.exists():
        return None

    with checkpoint_path.open("r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    current_metadata = get_source_metadata(source_path)

    for key, value in current_metadata.items():
        if checkpoint.get(key) != value:
            raise ValueError(
                f"Cannot resume: source metadata changed ({key}). "
                "Remove the checkpoint and restart processing."
            )

    if checkpoint.get("chunksize") != chunksize:
        raise ValueError(
            "Cannot resume: chunksize differs from the saved checkpoint. "
            "Remove the checkpoint and restart processing."
        )

    return checkpoint


def save_checkpoint(
    checkpoint_path: Path,
    source_path: Path,
    chunksize: int,
    next_source_row: int,
    output_size: int,
    emotion_counts: Dict[str, int],
) -> None:
    # Atomically save the current processing state.
    checkpoint = {
        **get_source_metadata(source_path),
        "chunksize": chunksize,
        "next_source_row": next_source_row,
        "output_size": output_size,
        "emotion_counts": emotion_counts,
    }

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(checkpoint, file, indent=2)

    temporary_path.replace(checkpoint_path)


def restore_output(
    output_path: Path,
    output_size: int,
) -> None:
    """
    Remove output written after the last saved checkpoint.

    This prevents duplicate records if a job was interrupted
    after writing output but before saving its checkpoint.
    """
    if output_size == 0:
        if output_path.exists():
            output_path.unlink()
        return

    if not output_path.exists():
        raise FileNotFoundError(
            "Checkpoint exists, but its output file is missing. "
            "Restart processing from the beginning."
        )

    with output_path.open("r+b") as file:
        file.truncate(output_size)


def clear_checkpoint(checkpoint_path: Path) -> None:
    """Remove a checkpoint after successful processing."""
    checkpoint_path.unlink(missing_ok=True)
