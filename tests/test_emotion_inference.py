import pandas as pd
import pytest

from climatelens.emotion_classification.inference import emotion_analysis

pytest.importorskip("torch")
pytest.importorskip("transformers")
em = pytest.importorskip(
    "src.climatelens.emotion_classification.pipeline", reason="heavy ML deps not installed"
)

GO_EMOTIONS = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]


class FakeEmotionAnalyzer:
    """Simulate the output of a 28-label GoEmotions classifier."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((texts, kwargs))

        results = []

        for _ in texts:
            scores = [{"label": label, "score": 0.01} for label in GO_EMOTIONS]

            # Give three emotions distinct highest scores.
            scores[GO_EMOTIONS.index("joy")]["score"] = 0.95
            scores[GO_EMOTIONS.index("gratitude")]["score"] = 0.85
            scores[GO_EMOTIONS.index("admiration")]["score"] = 0.75

            results.append(scores)

        return results


def test_goemotions_multi_label_inference():
    df = pd.DataFrame(
        {
            "text": [
                "I am so happy about this!",
                "I really appreciate everyone's help.",
            ]
        }
    )

    analyzer = FakeEmotionAnalyzer()

    result = emotion_analysis(
        df.copy(),
        analyzer,
        text_col="text",
        batch_size=2,
        multi=True,
    )

    # Both records should receive predictions.
    assert len(result) == 2

    # The highest-scoring emotion should become the primary label.
    assert result["emotion_label"].tolist() == ["joy", "joy"]

    # Confidence should match the highest-scoring emotion.
    assert result["emotion_proba"].tolist() == [0.95, 0.95]

    # Each record should contain its top three predictions.
    assert len(result.loc[0, "all_emotions"]) == 3
    assert result.loc[0, "all_emotions"][0]["label"] == "joy"
    assert result.loc[0, "all_emotions"][1]["label"] == "gratitude"
    assert result.loc[0, "all_emotions"][2]["label"] == "admiration"

    # The formatted top-three column should be populated.
    assert "joy (0.95)" in result.loc[0, "top3_emotions"]

    # Verify the inference function requested the expected tokenizer settings.
    assert analyzer.calls[0][1]["padding"] is True
    assert analyzer.calls[0][1]["truncation"] is True
    assert analyzer.calls[0][1]["max_length"] == 512


def test_inference_processes_batches():
    df = pd.DataFrame({"text": ["Text one", "Text two", "Text three"]})

    analyzer = FakeEmotionAnalyzer()

    result = emotion_analysis(
        df.copy(),
        analyzer,
        text_col="text",
        batch_size=2,
        multi=True,
    )

    assert len(result) == 3
    assert len(analyzer.calls) == 2
    assert len(analyzer.calls[0][0]) == 2
    assert len(analyzer.calls[1][0]) == 1


def test_inference_rejects_missing_text_column():
    df = pd.DataFrame({"other_column": ["Some text"]})

    analyzer = FakeEmotionAnalyzer()

    try:
        emotion_analysis(df, analyzer)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "no valid text column" in str(exc)
