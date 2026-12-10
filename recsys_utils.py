"""Các hàm dùng chung cho chia dữ liệu và đánh giá Top-K."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import pandas as pd


def temporal_train_test_split(
    ratings: pd.DataFrame,
    timestamp_col: str = "Timestamp",
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Chia theo thời gian toàn cục; mọi timestamp Train phải nhỏ hơn Test.

    Các bản ghi có cùng timestamp ở mốc chia được đưa toàn bộ sang Test để
    không đặt các sự kiện cùng thời điểm vào cả hai tập.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction phải nằm giữa 0 và 1.")
    if timestamp_col not in ratings.columns:
        raise ValueError(f"Thiếu cột thời gian: {timestamp_col}")

    work = ratings.copy()
    work[timestamp_col] = pd.to_numeric(work[timestamp_col], errors="coerce")
    work = work.dropna(subset=[timestamp_col])
    if len(work) < 2:
        raise ValueError("Không đủ dữ liệu hợp lệ để chia Train/Test.")

    ordered = work[timestamp_col].sort_values(kind="mergesort").reset_index(drop=True)
    split_pos = min(max(int(len(ordered) * train_fraction), 1), len(ordered) - 1)
    cutoff_timestamp = int(ordered.iloc[split_pos])

    train_df = work.loc[work[timestamp_col] < cutoff_timestamp].copy()
    test_df = work.loc[work[timestamp_col] >= cutoff_timestamp].copy()

    # Trường hợp biên hiếm: nếu timestamp ở mốc đầu/cuối khiến một tập rỗng,
    # dùng mốc timestamp duy nhất gần nhất để vẫn giữ thứ tự thời gian nghiêm ngặt.
    if train_df.empty or test_df.empty:
        unique_times = ordered.drop_duplicates().to_list()
        if len(unique_times) < 2:
            raise ValueError("Dữ liệu chỉ có một timestamp, không thể Temporal Split.")
        split_time = unique_times[min(max(int(len(unique_times) * train_fraction), 1), len(unique_times) - 1)]
        cutoff_timestamp = int(split_time)
        train_df = work.loc[work[timestamp_col] < cutoff_timestamp].copy()
        test_df = work.loc[work[timestamp_col] >= cutoff_timestamp].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Temporal Split tạo tập Train hoặc Test rỗng.")

    max_train_time = int(train_df[timestamp_col].max())
    min_test_time = int(test_df[timestamp_col].min())
    if max_train_time >= min_test_time:
        raise AssertionError("Temporal Split không bảo đảm Train xảy ra trước Test.")

    return train_df, test_df, cutoff_timestamp


def topk_metrics_for_user(
    ranked_items: Sequence[str],
    relevant_items: Iterable[str],
    k: int = 10,
) -> dict[str, float]:
    """Tính Precision@K, Recall@K, binary NDCG@K và HitRate cho một user."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0.")

    relevant = set(relevant_items)
    if not relevant:
        return {
            f"Precision@{k}": 0.0,
            f"Recall@{k}": 0.0,
            f"NDCG@{k}": 0.0,
            f"HitRate@{k}": 0.0,
        }

    top_items = list(ranked_items[:k])
    hits = sum(1 for item in top_items if item in relevant)

    # Precision dùng mẫu số cố định K theo định nghĩa Precision@K.
    precision = hits / float(k)
    recall = hits / float(len(relevant))

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item in enumerate(top_items)
        if item in relevant
    )
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        f"Precision@{k}": precision,
        f"Recall@{k}": recall,
        f"NDCG@{k}": ndcg,
        f"HitRate@{k}": 1.0 if hits > 0 else 0.0,
    }
