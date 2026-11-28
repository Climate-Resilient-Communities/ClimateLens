"""Tests for chunked CSV reading in emotion_classification._process_one."""

from types import SimpleNamespace

import pandas as pd
import pytest

# Assumes src/climatelens/models/emotion_classification.py.
# Adjust this import if the module is stored elsewhere.
import climatelens.emotion_classification.pipeline as emotion_module

pytest.importorskip("torch")
pytest.importorskip("transformers")
em = pytest.importorskip(
    "src.climatelens.emotion_classification.pipeline", reason="heavy ML deps not installed"
)


def make_spec(csv_path):
    return SimpleNamespace(
        name="test_dataset",
        path=csv_path,
        text_column="text",
        cleaned_text_column="cleaned_text",
        emotion_profile="default",
    )


def fake_emotion_analysis(df, analyzer, text_col=None, multi=False):
    """Mock inference so tests do not load a Hugging Face model."""
    result = df.copy()
    result["emotion_label"] = [
        "positive" if "good" in str(text).lower() else "neutral" for text in result[text_col]
    ]
    result["emotion_proba"] = 0.9
    return result


def configure_mocks(monkeypatch):
    monkeypatch.setattr(emotion_module, "choose_emotion_model", lambda profile, models: object())
    monkeypatch.setattr(emotion_module, "emotion_analysis", fake_emotion_analysis)


def test_full_dataset_is_read_and_written_in_chunks(tmp_path, monkeypatch):
    configure_mocks(monkeypatch)

    source = tmp_path / "input.csv"
    output = tmp_path / "output.csv"
    pd.DataFrame(
        {"text": ["good one", "another good one", "", "neutral one", "good again", None]}
    ).to_csv(source, index=False)

    chunk_sizes = []

    def tracking_analysis(df, analyzer, text_col=None, multi=False):
        chunk_sizes.append(len(df))
        return fake_emotion_analysis(df, analyzer, text_col, multi)

    monkeypatch.setattr(emotion_module, "emotion_analysis", tracking_analysis)

    result, counts = emotion_module._process_one(
        make_spec(source),
        {"default": object()},
        chunksize=2,
        output_path=output,
    )

    saved = pd.read_csv(output)

    assert result is None
    assert chunk_sizes == [2, 1, 1]
    assert len(saved) == 4
    assert saved["emotion_label"].notna().all()
    assert sum(counts.values()) == 4


def test_sample_mode_returns_requested_number_of_rows(tmp_path, monkeypatch):
    configure_mocks(monkeypatch)

    source = tmp_path / "input.csv"
    pd.DataFrame({"text": [f"review {i}" for i in range(10)]}).to_csv(source, index=False)

    result, counts = emotion_module._process_one(
        make_spec(source),
        {"default": object()},
        sample_size=4,
        seed=42,
        chunksize=3,
    )

    assert result is not None
    assert len(result) == 4
    assert "emotion_label" in result.columns
    assert sum(counts.values()) == 4


def test_nonpositive_chunksize_is_rejected(tmp_path):
    source = tmp_path / "input.csv"
    pd.DataFrame({"text": ["example"]}).to_csv(source, index=False)

    with pytest.raises(ValueError, match="chunksize"):
        emotion_module._process_one(
            make_spec(source),
            {"default": object()},
            chunksize=0,
            output_path=tmp_path / "output.csv",
        )
