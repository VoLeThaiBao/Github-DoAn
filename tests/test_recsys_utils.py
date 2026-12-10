import pandas as pd
import pytest

from recsys_utils import temporal_train_test_split, topk_metrics_for_user


def test_temporal_split_strictly_orders_train_before_test():
    frame = pd.DataFrame({
        "User_ID": ["u1", "u1", "u2", "u2", "u3", "u3"],
        "Item_ID": ["i1", "i2", "i1", "i3", "i2", "i3"],
        "Rating": [5, 4, 3, 5, 2, 4],
        "Timestamp": [10, 20, 30, 40, 50, 60],
    })
    train, test, cutoff = temporal_train_test_split(frame, train_fraction=0.67)
    assert not train.empty
    assert not test.empty
    assert train["Timestamp"].max() < test["Timestamp"].min()
    assert cutoff == test["Timestamp"].min()
    assert len(train) + len(test) == len(frame)


def test_temporal_split_keeps_equal_cutoff_timestamp_together_in_test():
    frame = pd.DataFrame({
        "User_ID": ["u1", "u2", "u3", "u4", "u5"],
        "Item_ID": ["a", "b", "c", "d", "e"],
        "Rating": [5, 4, 3, 2, 1],
        "Timestamp": [1, 2, 2, 2, 3],
    })
    train, test, _ = temporal_train_test_split(frame, train_fraction=0.6)
    assert train["Timestamp"].max() < test["Timestamp"].min()
    assert set(train["Timestamp"]).isdisjoint(set(test["Timestamp"]))


def test_topk_metrics_uses_fixed_k_precision_and_binary_ndcg():
    result = topk_metrics_for_user(
        ranked_items=["a", "x", "b", "y"],
        relevant_items={"a", "b", "c"},
        k=4,
    )
    assert result["Precision@4"] == pytest.approx(2 / 4)
    assert result["Recall@4"] == pytest.approx(2 / 3)
    assert result["HitRate@4"] == 1.0
    assert 0.0 < result["NDCG@4"] <= 1.0


def test_topk_no_relevant_items_returns_zero():
    result = topk_metrics_for_user(["a", "b"], set(), k=2)
    assert all(value == 0.0 for value in result.values())


def test_topk_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        topk_metrics_for_user(["a"], {"a"}, k=0)


def test_candidate_evaluation_excludes_items_already_rated_in_train():
    from train_recommender import build_topk_evaluation_cases

    train = pd.DataFrame({
        "User_ID": ["u1", "u2", "u2", "u3"],
        "Item_ID": ["already_seen", "target", "negative_1", "negative_2"],
        "Rating": [5, 4, 3, 4],
        "Timestamp": [1, 1, 1, 1],
    })
    test = pd.DataFrame({
        "User_ID": ["u1", "u1"],
        "Item_ID": ["already_seen", "target"],
        "Rating": [5, 5],
        "Timestamp": [2, 2],
    })

    cases = build_topk_evaluation_cases(train, test, max_users=10, negatives_per_user=2)
    assert len(cases) == 1
    user_id, candidates, relevant = cases[0]
    assert user_id == "u1"
    assert relevant == {"target"}
    assert "already_seen" not in candidates
    assert "target" in candidates
    assert set(candidates).issubset(set(train["Item_ID"]))
