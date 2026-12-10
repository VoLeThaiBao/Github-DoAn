"""Huấn luyện và đánh giá hệ thống gợi ý Amazon Electronics.

Dữ liệu đầu vào bắt buộc (đặt cạnh file này):
  - reviews.json.gz
  - meta_Electronics.json.gz

Quy trình:
  1. Đọc và kiểm tra dữ liệu JSON Lines trong gzip.
  2. Temporal Split 80/20 theo unixReviewTime.
  3. Huấn luyện Popularity và SVD chỉ trên Train.
  4. GridSearchCV chỉ chạy trên Train; Test được giữ độc lập đến bước đánh giá.
  5. KNN lấy tối đa 70.000 tương tác từ Train vì giới hạn RAM.
  6. Đánh giá RMSE/MAE trên cùng Test; Top-K trên cùng candidate sets.
  7. Lưu model, bảng sản phẩm, metric và thông tin tái lập.
"""
from __future__ import annotations

import gzip
import json
import ast
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import joblib

from recsys_utils import temporal_train_test_split, topk_metrics_for_user


# ============================= CẤU HÌNH =============================
BASE_DIR = Path(__file__).resolve().parent
REVIEWS_FILE = BASE_DIR / "reviews.json.gz"
META_FILE = BASE_DIR / "meta_Electronics.json.gz"

TRAIN_FRACTION = 0.80
RELEVANCE_THRESHOLD = 4.0
TOP_K = 10
KNN_MAX_INTERACTIONS = 70_000
# KNNBasic vật chất hóa ma trận cosine n_items x n_items dạng float64.
# 5.000 items tương ứng khoảng 191 MiB cho ma trận chính (chưa tính overhead).
KNN_MAX_ITEMS = 5_000
MAX_TOPK_EVAL_USERS = 300
NEGATIVE_CANDIDATES_PER_USER = 500
RANDOM_STATE = 42
CV_FOLDS = 3

# Lưới tham số nhỏ để hạn chế thời gian/RAM nhưng vẫn có nhiều cấu hình để so sánh.
SVD_PARAM_GRID = {
    "n_factors": [50, 100],
    "n_epochs": [20],
    "lr_all": [0.005],
    "reg_all": [0.02, 0.05],
}

OUTPUT_MODEL = BASE_DIR / "best_svd_model.joblib"
OUTPUT_PRODUCTS = BASE_DIR / "popular_items_with_meta.csv"
OUTPUT_METRICS = BASE_DIR / "model_comparison_metrics.csv"
OUTPUT_MODEL_TEXT = BASE_DIR / "best_svd_model.txt"
OUTPUT_METADATA = BASE_DIR / "model_metadata.json"
OUTPUT_EDA = BASE_DIR / "eda_summary.txt"


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def require_input_files() -> None:
    missing = [str(p.name) for p in (REVIEWS_FILE, META_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Không tìm thấy dữ liệu đầu vào: " + ", ".join(missing)
            + ". Hãy đặt reviews.json.gz và meta_Electronics.json.gz cạnh train_recommender.py."
        )


def load_reviews_gzip(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Đọc JSON Lines theo dòng, chỉ giữ 4 trường cần thiết để giảm RAM."""
    users: list[str] = []
    items: list[str] = []
    ratings: list[float] = []
    timestamps: list[int] = []

    counters = {"lines_read": 0, "malformed": 0, "missing_required": 0, "invalid_rating": 0}
    log(f"Đang đọc dữ liệu đánh giá từ {path.name}...")
    start = time.perf_counter()

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            counters["lines_read"] += 1
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                counters["malformed"] += 1
                continue

            user_id = row.get("reviewerID")
            item_id = row.get("asin")
            rating = row.get("overall")
            timestamp = row.get("unixReviewTime")

            if user_id is None or item_id is None or rating is None or timestamp is None:
                counters["missing_required"] += 1
                continue

            try:
                rating_value = float(rating)
                timestamp_value = int(float(timestamp))
            except (TypeError, ValueError, OverflowError):
                counters["missing_required"] += 1
                continue

            if not 1.0 <= rating_value <= 5.0:
                counters["invalid_rating"] += 1
                continue

            users.append(str(user_id))
            items.append(str(item_id))
            ratings.append(rating_value)
            timestamps.append(timestamp_value)

    ratings_df = pd.DataFrame({
        "User_ID": pd.Series(users, dtype="object"),
        "Item_ID": pd.Series(items, dtype="object"),
        "Rating": np.asarray(ratings, dtype=np.float32),
        "Timestamp": np.asarray(timestamps, dtype=np.int64),
    })

    before_dedup = len(ratings_df)
    ratings_df = ratings_df.drop_duplicates(
        subset=["User_ID", "Item_ID", "Rating", "Timestamp"]
    ).reset_index(drop=True)
    counters["exact_duplicates_removed"] = before_dedup - len(ratings_df)

    log(
        f"Đọc {len(ratings_df):,} tương tác hợp lệ sau khi loại bản ghi trùng; "
        f"thời gian {time.perf_counter() - start:.1f}s."
    )
    return ratings_df, counters


def flatten_metadata_value(value: Any) -> str:
    """Chuyển text/list lồng nhau thành chuỗi dùng được trong CSV."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return str(value).strip()
    if isinstance(value, list):
        parts = [flatten_metadata_value(v) for v in value]
        return " | ".join(p for p in parts if p)
    if isinstance(value, dict):
        return " | ".join(
            f"{k}: {flatten_metadata_value(v)}" for k, v in value.items() if v is not None
        )
    return ""


def parse_metadata_record(line: str) -> dict[str, Any] | None:
    """Đọc một record metadata theo JSON chuẩn hoặc Python-literal dạng dict.

    Một số bản Amazon metadata cũ lưu từng record dưới dạng dict dùng dấu nháy
    đơn (Python repr), không phải JSON chuẩn. ast.literal_eval chỉ phân tích literal,
    không thực thi mã như eval().
    """
    text = line.strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError, MemoryError):
            return None
    return value if isinstance(value, dict) else None


def iter_json_array_records(stream, chunk_size: int = 1024 * 1024) -> Iterator[Any]:
    """Đọc tuần tự từng phần tử từ một JSON array lớn, không nạp cả file vào RAM."""
    decoder = json.JSONDecoder()
    buffer = ""
    pos = 0
    started = False
    eof = False

    while True:
        if pos >= len(buffer) and not eof:
            chunk = stream.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                eof = True

        while pos < len(buffer) and buffer[pos].isspace():
            pos += 1

        if not started:
            if pos >= len(buffer):
                if eof:
                    return
                continue
            if buffer[pos] != "[":
                raise ValueError("Metadata JSON array không bắt đầu bằng '['.")
            pos += 1
            started = True
            continue

        while pos < len(buffer) and (buffer[pos].isspace() or buffer[pos] == ","):
            pos += 1

        if pos >= len(buffer):
            if eof:
                return
            # Giữ phần buffer chưa tiêu thụ, rồi đọc thêm.
            buffer = buffer[pos:]
            pos = 0
            chunk = stream.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                eof = True
            continue

        if buffer[pos] == "]":
            return

        try:
            record, end_pos = decoder.raw_decode(buffer, pos)
        except json.JSONDecodeError:
            if eof:
                raise
            # Record có thể bị cắt giữa hai chunk; giữ lại record chưa hoàn tất.
            buffer = buffer[pos:]
            pos = 0
            chunk = stream.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                eof = True
            continue

        pos = end_pos
        yield record

        if pos > chunk_size:
            buffer = buffer[pos:]
            pos = 0


def read_metadata_for_catalog(path: Path, catalog_items: set[str]) -> pd.DataFrame:
    """Đọc metadata dạng JSON array, JSON Lines hoặc Python dict repr theo luồng."""
    metadata: dict[str, dict[str, str]] = {}
    malformed = 0
    parsed = 0
    log(f"Đang ghép tên sản phẩm từ {path.name}...")
    start = time.perf_counter()

    def keep_record(row: Any) -> None:
        nonlocal parsed
        if not isinstance(row, dict):
            return
        parsed += 1
        item_id = row.get("asin")
        if item_id is None:
            item_id = row.get("parent_asin")
        if item_id is None:
            return
        item_id = str(item_id)
        if item_id not in catalog_items or item_id in metadata:
            return
        metadata[item_id] = {
            "Item_Name": flatten_metadata_value(row.get("title")),
            "Brand": flatten_metadata_value(row.get("brand")),
            "Category": flatten_metadata_value(row.get("categories")),
        }

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        # Nhận diện cấu trúc file. Bản metadata có thể là JSON array pretty-print,
        # JSON Lines hoặc từng dòng Python dict repr.
        prefix = stream.read(8192)
        stream.seek(0)
        first_non_space = next((char for char in prefix if not char.isspace()), "")

        if first_non_space == "[":
            try:
                for row in iter_json_array_records(stream):
                    keep_record(row)
                    if len(metadata) >= len(catalog_items):
                        break
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Không thể đọc metadata dạng JSON array trong {path.name}: {exc}"
                ) from exc
        else:
            for line in stream:
                if not line.strip():
                    continue
                row = parse_metadata_record(line)
                if row is None:
                    malformed += 1
                    continue
                keep_record(row)
                if len(metadata) >= len(catalog_items):
                    break

    records = [
        {"Item_ID": item_id, **fields}
        for item_id, fields in metadata.items()
    ]
    meta_df = pd.DataFrame(records, columns=["Item_ID", "Item_Name", "Brand", "Category"])
    log(
        f"Đọc được {parsed:,} record metadata hợp lệ; ghép được "
        f"{len(meta_df):,}/{len(catalog_items):,} sản phẩm; "
        f"dòng không đọc được: {malformed:,}; thời gian {time.perf_counter() - start:.1f}s."
    )
    if catalog_items and meta_df.empty:
        log("CẢNH BÁO: Không ghép được metadata. Hãy kiểm tra file có đúng danh mục Electronics không.")
    return meta_df


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size == 0 or y_true.size != y_pred.size:
        raise ValueError("Dữ liệu tính RMSE/MAE rỗng hoặc không cùng kích thước.")
    errors = y_true - y_pred
    return float(np.sqrt(np.mean(errors ** 2))), float(np.mean(np.abs(errors)))


def build_topk_evaluation_cases(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_users: int = MAX_TOPK_EVAL_USERS,
    negatives_per_user: int = NEGATIVE_CANDIDATES_PER_USER,
    evaluation_items: set[str] | None = None,
    eligible_user_ids: set[str] | None = None,
) -> list[tuple[str, list[str], set[str]]]:
    """Tạo candidate set giống nhau cho mọi mô hình.

    Relevant items: rating >= ngưỡng, đã có trong catalog Train, và chưa được
    chính người dùng đánh giá ở Train. Negative items được lấy mẫu từ catalog
    Train, loại các item đã có lịch sử và item relevant của user.
    """
    catalog_items = set(train_df["Item_ID"].astype(str).unique())
    if evaluation_items is not None:
        catalog_items &= {str(x) for x in evaluation_items}
    catalog_sorted = sorted(catalog_items)
    train_user_ids = set(train_df["User_ID"].astype(str).unique())
    if eligible_user_ids is not None:
        train_user_ids &= {str(x) for x in eligible_user_ids}

    relevant_by_user: dict[str, set[str]] = {}
    relevant_test = test_df.loc[
        (test_df["Rating"] >= RELEVANCE_THRESHOLD)
        & test_df["Item_ID"].astype(str).isin(catalog_items)
    ]

    # Chỉ tổng hợp lịch sử Train cho các user cuối cùng được đưa vào đánh giá,
    # tránh tạo hàng trăm nghìn Python set không cần thiết.
    for user_id, group in relevant_test.groupby("User_ID"):
        user_id = str(user_id)
        if user_id not in train_user_ids:
            continue
        relevant = set(group["Item_ID"].astype(str).unique())
        if relevant:
            relevant_by_user[user_id] = relevant

    eligible_users = sorted(relevant_by_user)
    if not eligible_users:
        log("Cảnh báo: không tìm được người dùng có item relevant trong catalog Train để tính Top-K.")
        return []

    rng = np.random.default_rng(RANDOM_STATE)
    if len(eligible_users) > max_users:
        chosen = rng.choice(np.asarray(eligible_users, dtype=object), size=max_users, replace=False)
        eligible_users = sorted(str(x) for x in chosen)

    selected_train = train_df.loc[train_df["User_ID"].astype(str).isin(eligible_users), ["User_ID", "Item_ID"]]
    user_rated = selected_train.groupby("User_ID")["Item_ID"].agg(lambda s: set(s.astype(str))).to_dict()

    catalog_array = np.asarray(catalog_sorted, dtype=object)
    cases: list[tuple[str, list[str], set[str]]] = []

    for user_id in eligible_users:
        already_seen = user_rated.get(user_id, set())
        relevant = relevant_by_user[user_id] - already_seen
        if not relevant:
            continue
        negative_pool = [
            item_id for item_id in catalog_array
            if item_id not in already_seen and item_id not in relevant
        ]

        if len(negative_pool) > negatives_per_user:
            sampled_negatives = rng.choice(
                np.asarray(negative_pool, dtype=object),
                size=negatives_per_user,
                replace=False,
            ).tolist()
        else:
            sampled_negatives = list(negative_pool)

        candidates = sorted(relevant) + sorted(str(x) for x in sampled_negatives)
        cases.append((user_id, candidates, relevant))

    return cases


def evaluate_models_topk(
    cases: list[tuple[str, list[str], set[str]]],
    popularity_df: pd.DataFrame,
    svd_model: Any,
    knn_model: Any,
    k: int = TOP_K,
) -> tuple[dict[str, dict[str, float]], float]:
    """Đánh giá mọi mô hình trên cùng user/candidate sets."""
    if not cases:
        empty = {name: {f"{m}@{k}": float("nan") for m in ["Precision", "Recall", "NDCG", "HitRate"]}
                 for name in ["Baseline (Popularity)", "KNN Basic (70k Train Sample)", "SVD"]}
        return empty, 0.0

    pop_map = popularity_df.set_index("Item_ID")[["avg_rating", "rating_count"]].to_dict("index")
    accumulators: dict[str, list[dict[str, float]]] = {
        "Baseline (Popularity)": [],
        "KNN Basic (70k Train Sample)": [],
        "SVD": [],
    }

    start = time.perf_counter()
    for user_id, candidates, relevant in cases:
        # Baseline theo đúng thứ tự popularity trong ứng dụng: lượt đánh giá,
        # sau đó điểm trung bình; tie-break theo Item_ID để kết quả tái lập.
        baseline_ranked = sorted(
            candidates,
            key=lambda item_id: (
                -int(pop_map.get(item_id, {}).get("rating_count", 0)),
                -float(pop_map.get(item_id, {}).get("avg_rating", 0.0)),
                str(item_id),
            ),
        )

        svd_scored = [
            (item_id, float(svd_model.predict(user_id, item_id, verbose=False).est))
            for item_id in candidates
        ]
        svd_ranked = [item_id for item_id, _ in sorted(svd_scored, key=lambda pair: (-pair[1], str(pair[0])))]

        knn_scored = [
            (item_id, float(knn_model.predict(user_id, item_id, verbose=False).est))
            for item_id in candidates
        ]
        knn_ranked = [item_id for item_id, _ in sorted(knn_scored, key=lambda pair: (-pair[1], str(pair[0])))]

        accumulators["Baseline (Popularity)"].append(topk_metrics_for_user(baseline_ranked, relevant, k))
        accumulators["KNN Basic (70k Train Sample)"].append(topk_metrics_for_user(knn_ranked, relevant, k))
        accumulators["SVD"].append(topk_metrics_for_user(svd_ranked, relevant, k))

    elapsed = time.perf_counter() - start
    averaged: dict[str, dict[str, float]] = {}
    for model_name, rows in accumulators.items():
        averaged[model_name] = {
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in rows[0]
        }
    return averaged, elapsed


def write_text_report(
    reviews_stats: dict[str, int],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cutoff: int,
    best_params: dict[str, Any],
    grid_seconds: float,
    knn_rows: int,
    topk_users: int,
    topk_seconds: float,
) -> None:
    cutoff_dt = datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat()
    lines = [
        "BÁO CÁO TÓM TẮT THỰC NGHIỆM RECOMMENDER SYSTEM",
        "=" * 60,
        f"Nguồn reviews: {REVIEWS_FILE.name}",
        f"Nguồn metadata: {META_FILE.name}",
        f"Tổng tương tác hợp lệ: {len(train_df) + len(test_df):,}",
        f"Train: {len(train_df):,} ({len(train_df)/(len(train_df)+len(test_df)):.2%})",
        f"Test: {len(test_df):,} ({len(test_df)/(len(train_df)+len(test_df)):.2%})",
        f"Timestamp cutoff (UTC): {cutoff_dt}",
        f"Train max timestamp: {int(train_df.Timestamp.max())}",
        f"Test min timestamp: {int(test_df.Timestamp.min())}",
        f"Users Train: {train_df.User_ID.nunique():,}",
        f"Items Train: {train_df.Item_ID.nunique():,}",
        f"KNN interactions used: {knn_rows:,}",
        f"KNN item cap: {KNN_MAX_ITEMS:,}",
        f"Top-K evaluation catalog/users: KNN-supported items and users only",
        f"GridSearchCV folds: {CV_FOLDS}",
        f"GridSearchCV seconds: {grid_seconds:.2f}",
        f"Best SVD params: {json.dumps(best_params, ensure_ascii=False)}",
        f"Top-K evaluated users: {topk_users:,}",
        f"Top-K evaluation seconds: {topk_seconds:.2f}",
        "",
        "KIỂM TRA DỮ LIỆU:",
    ]
    lines.extend(f"{key}: {value:,}" for key, value in reviews_stats.items())
    OUTPUT_EDA.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    require_input_files()

    # Import cục bộ để các hàm tiện ích vẫn có thể được kiểm thử độc lập.
    from surprise import Dataset, Reader, SVD, KNNBasic
    from surprise.model_selection import GridSearchCV

    # 1. Đọc dữ liệu và làm sạch tối thiểu.
    ratings_df, reviews_stats = load_reviews_gzip(REVIEWS_FILE)
    if ratings_df.empty:
        raise RuntimeError("Không có dữ liệu đánh giá hợp lệ sau tiền xử lý.")

    log("Thống kê dữ liệu sau làm sạch:")
    log(
        f"Interactions={len(ratings_df):,}; Users={ratings_df.User_ID.nunique():,}; "
        f"Items={ratings_df.Item_ID.nunique():,}; Sparsity="
        f"{(1 - len(ratings_df)/(ratings_df.User_ID.nunique()*ratings_df.Item_ID.nunique())):.6%}"
    )
    rating_dist = ratings_df["Rating"].value_counts().sort_index()
    log("Phân phối rating: " + ", ".join(f"{rating:g} sao={count:,}" for rating, count in rating_dist.items()))

    # 2. Chia theo thời gian. Không được fit scaler/statistic/model từ Test.
    train_df, test_df, cutoff = temporal_train_test_split(
        ratings_df, timestamp_col="Timestamp", train_fraction=TRAIN_FRACTION
    )
    # Lưu tổng số tương tác trước khi giải phóng DataFrame gốc.
    total_interactions = len(train_df) + len(test_df)
    del ratings_df
    import gc
    gc.collect()
    log(
        f"Temporal Split cutoff={cutoff} | Train={len(train_df):,} "
        f"({len(train_df)/total_interactions:.2%}) | Test={len(test_df):,} "
        f"({len(test_df)/total_interactions:.2%})"
    )
    log(f"Train max timestamp={train_df.Timestamp.max()} | Test min timestamp={test_df.Timestamp.min()}")

    reader = Reader(rating_scale=(1.0, 5.0))
    train_data = Dataset.load_from_df(train_df[["User_ID", "Item_ID", "Rating"]], reader)
    trainset = train_data.build_full_trainset()
    testset = list(test_df[["User_ID", "Item_ID", "Rating"]].itertuples(index=False, name=None))
    global_mean = float(train_df["Rating"].mean())

    # 3. Baseline Popularity chỉ trên Train.
    log("Đang tạo Baseline Popularity chỉ từ Train...")
    start = time.perf_counter()
    popularity_df = (
        train_df.groupby("Item_ID", as_index=False)
        .agg(avg_rating=("Rating", "mean"), rating_count=("Rating", "count"))
        .sort_values(["rating_count", "avg_rating", "Item_ID"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    baseline_train_seconds = time.perf_counter() - start
    catalog_items = set(popularity_df["Item_ID"].astype(str))

    # 4. Bổ sung metadata nhưng chỉ đọc các sản phẩm trong catalog Train.
    meta_df = read_metadata_for_catalog(META_FILE, catalog_items)
    popularity_with_meta = popularity_df.merge(meta_df, on="Item_ID", how="left")
    for column in ["Item_Name", "Brand", "Category"]:
        popularity_with_meta[column] = popularity_with_meta[column].fillna("")
    popularity_with_meta["Item_Name"] = popularity_with_meta["Item_Name"].replace("", "Sản phẩm không có tên")
    popularity_with_meta.to_csv(OUTPUT_PRODUCTS, index=False, encoding="utf-8-sig")
    log(f"Đã lưu {OUTPUT_PRODUCTS.name}: {len(popularity_with_meta):,} sản phẩm.")

    # 5. GridSearchCV CHỈ trên Dataset Train.
    log("Bắt đầu GridSearchCV SVD trên Train (Test chưa được sử dụng)...")
    start = time.perf_counter()
    grid_search = GridSearchCV(
        SVD,
        SVD_PARAM_GRID,
        measures=["rmse"],
        cv=CV_FOLDS,
        n_jobs=1,
        joblib_verbose=0,
    )
    grid_search.fit(train_data)
    grid_seconds = time.perf_counter() - start
    best_params = dict(grid_search.best_params["rmse"])
    del grid_search, train_data
    gc.collect()
    log(f"GridSearchCV hoàn tất trong {grid_seconds:.1f}s. Best params={best_params}")

    best_svd = SVD(**best_params, random_state=RANDOM_STATE, verbose=False)
    log("Huấn luyện SVD cuối cùng trên toàn bộ Train...")
    start = time.perf_counter()
    best_svd.fit(trainset)
    svd_train_seconds = time.perf_counter() - start
    log(f"SVD fit time: {svd_train_seconds:.2f}s")

    # 6. KNN: giữ tối đa 70k tương tác VÀ giới hạn số sản phẩm để ma trận
    # cosine n_items x n_items không vượt quá RAM. KNNBasic lưu ma trận dense.
    # Chọn catalog KNN gồm các item phổ biến nhất trong Train; sau đó lấy mẫu
    # tương tác trong catalog này. Giới hạn 5.000 items => ma trận float64 ~191 MiB.
    knn_catalog_items = set(
        train_df["Item_ID"].value_counts().head(KNN_MAX_ITEMS).index.astype(str)
    )
    knn_eligible_df = train_df.loc[
        train_df["Item_ID"].astype(str).isin(knn_catalog_items),
        ["User_ID", "Item_ID", "Rating"],
    ]
    knn_sample_n = min(KNN_MAX_INTERACTIONS, len(knn_eligible_df))
    knn_train_df = knn_eligible_df.sample(n=knn_sample_n, random_state=RANDOM_STATE)
    del knn_eligible_df
    gc.collect()

    knn_data = Dataset.load_from_df(knn_train_df[["User_ID", "Item_ID", "Rating"]], reader)
    knn_trainset = knn_data.build_full_trainset()
    knn_model = KNNBasic(
        k=40,
        min_k=1,
        sim_options={"name": "cosine", "user_based": False, "min_support": 1},
        verbose=False,
    )
    log(
        f"Huấn luyện Item-based KNN trên {knn_sample_n:,} tương tác từ Train, "
        f"tối đa {KNN_MAX_ITEMS:,} items (giới hạn ma trận similarity)..."
    )
    start = time.perf_counter()
    knn_model.fit(knn_trainset)
    knn_train_seconds = time.perf_counter() - start
    # Lưu số item/user trước khi giải phóng TrainSet.
    knn_train_items = int(knn_trainset.n_items)
    knn_user_ids = set(knn_train_df["User_ID"].astype(str).unique())
    knn_item_ids = set(knn_train_df["Item_ID"].astype(str).unique())
    estimated_similarity_mib = (knn_train_items ** 2 * 8) / (1024 ** 2)
    log(
        f"KNN fit time: {knn_train_seconds:.2f}s; users={len(knn_user_ids):,}; "
        f"items={knn_train_items:,}; ma trận cosine chính ~{estimated_similarity_mib:.1f} MiB"
    )
    del knn_data, knn_train_df, knn_trainset
    gc.collect()

    # 7. RMSE / MAE trên đúng một tập Test chung cho cả ba mô hình.
    log("Đánh giá RMSE/MAE trên cùng một tập Test...")
    y_true = test_df["Rating"].to_numpy(dtype=np.float64)
    item_avg = popularity_df.set_index("Item_ID")["avg_rating"].to_dict()
    start = time.perf_counter()
    baseline_pred = np.asarray([item_avg.get(iid, global_mean) for iid in test_df["Item_ID"]], dtype=np.float64)
    rmse_base, mae_base = calculate_regression_metrics(y_true, baseline_pred)
    baseline_eval_seconds = time.perf_counter() - start

    start = time.perf_counter()
    svd_predictions = best_svd.test(testset)
    svd_eval_seconds = time.perf_counter() - start
    svd_est = np.asarray([prediction.est for prediction in svd_predictions], dtype=np.float64)
    rmse_svd, mae_svd = calculate_regression_metrics(y_true, svd_est)
    del svd_predictions, svd_est
    gc.collect()

    start = time.perf_counter()
    knn_predictions = knn_model.test(testset)
    knn_eval_seconds = time.perf_counter() - start
    knn_est = np.asarray([prediction.est for prediction in knn_predictions], dtype=np.float64)
    rmse_knn, mae_knn = calculate_regression_metrics(y_true, knn_est)
    del knn_predictions, knn_est
    gc.collect()

    # 8. Đánh giá Top-K trên candidate set chung.
    log("Tạo candidate sets và đánh giá Top-K. Có thể mất thêm thời gian...")
    # So sánh Top-K trên cùng nhóm user/item mà KNN đã học được; điều này
    # tránh chấm KNN trên item/user ngoài tập huấn luyện của chính nó.
    cases = build_topk_evaluation_cases(
        train_df,
        test_df,
        evaluation_items=knn_item_ids,
        eligible_user_ids=knn_user_ids,
    )
    topk_results, topk_eval_seconds = evaluate_models_topk(
        cases, popularity_df, best_svd, knn_model, k=TOP_K
    )
    log(f"Đánh giá Top-K hoàn tất: {len(cases):,} users trong {topk_eval_seconds:.1f}s")

    # 9. Lưu model/metrics/metadata.
    model_rows = [
        {
            "Model": "Baseline (Popularity)",
            "Train_Interactions_Available": len(train_df),
            "Model_Train_Interactions": len(train_df),
            "Model_Train_Items": train_df["Item_ID"].nunique(),
            "Training_Time_Sec": baseline_train_seconds,
            "Evaluation_Time_Sec": baseline_eval_seconds,
            "RMSE": rmse_base,
            "MAE": mae_base,
            **topk_results["Baseline (Popularity)"],
        },
        {
            "Model": "KNN Basic (70k Train Sample)",
            "Train_Interactions_Available": len(train_df),
            "Model_Train_Interactions": knn_sample_n,
            "Model_Train_Items": knn_train_items,
            "Training_Time_Sec": knn_train_seconds,
            "Evaluation_Time_Sec": knn_eval_seconds,
            "RMSE": rmse_knn,
            "MAE": mae_knn,
            **topk_results["KNN Basic (70k Train Sample)"],
        },
        {
            "Model": "SVD (Temporal Train + CV)",
            "Train_Interactions_Available": len(train_df),
            "Model_Train_Interactions": len(train_df),
            "Model_Train_Items": train_df["Item_ID"].nunique(),
            "Training_Time_Sec": svd_train_seconds,
            "Evaluation_Time_Sec": svd_eval_seconds,
            "GridSearch_Time_Sec": grid_seconds,
            "RMSE": rmse_svd,
            "MAE": mae_svd,
            **topk_results["SVD"],
        },
    ]
    metrics_df = pd.DataFrame(model_rows)
    metrics_df["TopK_Evaluated_Users"] = len(cases)
    metrics_df["TopK_Negative_Candidates_Per_User"] = NEGATIVE_CANDIDATES_PER_USER
    metrics_df["TopK_Relevance_Threshold"] = RELEVANCE_THRESHOLD
    metrics_df["TopK_K"] = TOP_K
    metrics_df["TopK_Evaluation_Time_Sec"] = topk_eval_seconds
    metrics_df = metrics_df.round(6)
    metrics_df.to_csv(OUTPUT_METRICS, index=False, encoding="utf-8-sig")

    # Save model atomically to avoid leaving a partial artifact after interruption.
    temporary_model = OUTPUT_MODEL.with_suffix(".joblib.tmp")
    joblib.dump(best_svd, temporary_model, compress=0)
    os.replace(temporary_model, OUTPUT_MODEL)

    cutoff_dt = datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat()
    model_metadata = {
        "status": "trained",
        "split_strategy": "global_temporal_80_20",
        "train_fraction_requested": TRAIN_FRACTION,
        "actual_train_fraction": len(train_df) / (len(train_df) + len(test_df)),
        "cutoff_unix_timestamp": cutoff,
        "cutoff_utc": cutoff_dt,
        "train_interactions": len(train_df),
        "test_interactions": len(test_df),
        "train_users": int(train_df["User_ID"].nunique()),
        "train_items": int(train_df["Item_ID"].nunique()),
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "top_k": TOP_K,
        "topk_evaluated_users": len(cases),
        "negative_candidates_per_user": NEGATIVE_CANDIDATES_PER_USER,
        "knn_train_interactions": knn_sample_n,
        "knn_train_items": knn_train_items,
        "knn_max_items_cap": KNN_MAX_ITEMS,
        "knn_topk_evaluation_users": len(knn_user_ids),
        "knn_topk_evaluation_items": len(knn_item_ids),
        "grid_search_cv_folds": CV_FOLDS,
        "svd_best_params": best_params,
        "grid_search_time_sec": grid_seconds,
        "topk_evaluation_time_sec": topk_eval_seconds,
        "source_reviews_file": REVIEWS_FILE.name,
        "source_metadata_file": META_FILE.name,
        "random_state": RANDOM_STATE,
    }
    OUTPUT_METADATA.write_text(json.dumps(model_metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    model_text = [
        "SVD MODEL INFORMATION",
        f"split_strategy = {model_metadata['split_strategy']}",
        f"cutoff_utc = {cutoff_dt}",
        f"train_interactions = {len(train_df)}",
        f"test_interactions = {len(test_df)}",
        f"n_users = {train_df.User_ID.nunique()}",
        f"n_items = {train_df.Item_ID.nunique()}",
        f"global_mean = {global_mean:.8f}",
        f"n_factors = {best_params.get('n_factors')}",
        f"n_epochs = {best_params.get('n_epochs')}",
        f"lr_all = {best_params.get('lr_all')}",
        f"reg_all = {best_params.get('reg_all')}",
        f"cv_folds = {CV_FOLDS}",
        f"grid_search_time_sec = {grid_seconds:.4f}",
        f"svd_training_time_sec = {svd_train_seconds:.4f}",
    ]
    OUTPUT_MODEL_TEXT.write_text("\n".join(model_text), encoding="utf-8")
    write_text_report(
        reviews_stats, train_df, test_df, cutoff, best_params, grid_seconds,
        knn_sample_n, len(cases), topk_eval_seconds,
    )

    log("BẢNG KẾT QUẢ CUỐI:")
    print(metrics_df.to_string(index=False))
    log("ĐÃ LƯU: best_svd_model.joblib, best_svd_model.txt, model_metadata.json,")
    log("        popular_items_with_meta.csv, model_comparison_metrics.csv, eda_summary.txt")
    log("Hoàn tất. Test được giữ độc lập khỏi GridSearchCV và chỉ dùng ở bước đánh giá.")


if __name__ == "__main__":
    main()
