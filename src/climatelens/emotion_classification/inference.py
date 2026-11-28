from __future__ import annotations

from typing import Optional

import pandas as pd
from tqdm import tqdm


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
