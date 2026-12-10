"""Streamlit demo cho hệ thống gợi ý sản phẩm Electronics."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_svd_model.joblib"
PRODUCTS_PATH = BASE_DIR / "popular_items_with_meta.csv"
METRICS_PATH = BASE_DIR / "model_comparison_metrics.csv"
MODEL_METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Hệ thống Gợi ý Sản phẩm TMĐT",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang tải mô hình SVD...")
def load_svd_model():
    if not MODEL_PATH.exists():
        return None, f"Không tìm thấy {MODEL_PATH.name}. Hãy chạy train_recommender.py trước."
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:
        return None, f"Không thể tải mô hình: {exc}"


@st.cache_data(show_spinner=False)
def load_products():
    if not PRODUCTS_PATH.exists():
        return None, f"Không tìm thấy {PRODUCTS_PATH.name}. Hãy chạy train_recommender.py trước."
    try:
        frame = pd.read_csv(PRODUCTS_PATH, dtype={"Item_ID": str})
        required = {"Item_ID", "avg_rating", "rating_count", "Item_Name"}
        missing = required - set(frame.columns)
        if missing:
            return None, "CSV thiếu cột bắt buộc: " + ", ".join(sorted(missing))
        frame["avg_rating"] = pd.to_numeric(frame["avg_rating"], errors="coerce")
        frame["rating_count"] = pd.to_numeric(frame["rating_count"], errors="coerce").fillna(0).astype(int)
        frame["Item_Name"] = frame["Item_Name"].fillna("Sản phẩm không có tên").astype(str)
        frame = frame.dropna(subset=["Item_ID", "avg_rating"]).copy()
        frame["Item_ID"] = frame["Item_ID"].astype(str)
        return frame, None
    except Exception as exc:
        return None, f"Lỗi đọc danh mục sản phẩm: {exc}"


@st.cache_data(show_spinner=False)
def load_metrics():
    if not METRICS_PATH.exists():
        return None, f"Chưa có {METRICS_PATH.name}. Hãy chạy train_recommender.py để tạo kết quả mới."
    try:
        return pd.read_csv(METRICS_PATH), None
    except Exception as exc:
        return None, f"Không thể đọc bảng metric: {exc}"


@st.cache_data(show_spinner=False)
def load_model_metadata():
    if not MODEL_METADATA_PATH.exists():
        return None
    try:
        return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_product_name(row: pd.Series) -> str:
    name = str(row.get("Item_Name", "Sản phẩm không có tên"))
    return name if len(name) <= 90 else name[:87] + "..."


def render_product_card(row: pd.Series, column, prediction: float | None = None) -> None:
    with column:
        with st.container(border=True):
            st.markdown(f"**{get_product_name(row)}**")
            st.caption(f"Mã sản phẩm: `{row['Item_ID']}`")
            if prediction is not None:
                st.metric("Rating dự đoán", f"{prediction:.3f} / 5")
                st.caption("Điểm ước lượng từ mô hình, không phải xác suất mua hàng.")
            else:
                st.metric("Đánh giá trung bình", f"{float(row['avg_rating']):.2f} / 5")
                st.write(f"Lượt đánh giá: **{int(row['rating_count']):,}**")


def recommend_for_known_user(model, products_df: pd.DataFrame, user_id: str, top_k: int):
    """Dự đoán trên catalog mà SVD biết, đồng thời loại sản phẩm đã đánh giá."""
    trainset = model.trainset
    inner_uid = trainset.to_inner_uid(user_id)
    user_ratings = trainset.ur[inner_uid]
    rated_item_ids = {
        str(trainset.to_raw_iid(inner_iid))
        for inner_iid, _ in user_ratings
    }

    candidate_ids = []
    for item_id in products_df["Item_ID"].astype(str).tolist():
        if item_id in rated_item_ids:
            continue
        try:
            trainset.to_inner_iid(item_id)
            candidate_ids.append(item_id)
        except ValueError:
            # SVD không có nhân tố đã học cho sản phẩm ngoài train catalog.
            continue

    if not candidate_ids:
        return [], 0.0, len(rated_item_ids)

    start = time.perf_counter()
    scored = [
        (item_id, float(model.predict(user_id, item_id, verbose=False).est))
        for item_id in candidate_ids
    ]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    elapsed = time.perf_counter() - start
    return scored[:top_k], elapsed, len(rated_item_ids)


model, model_error = load_svd_model()
products_df, products_error = load_products()
metrics_df, metrics_error = load_metrics()
model_metadata = load_model_metadata()

st.title("🛒 Hệ thống hỗ trợ gợi ý sản phẩm thông minh")
st.caption("Baseline Popularity · Item-based KNN · SVD · Amazon Electronics 5-core")

if model_metadata is None or model_metadata.get("split_strategy") != "global_temporal_80_20":
    st.warning(
        "Mô hình/kết quả hiện có chưa được xác nhận là phiên bản Temporal Split mới. "
        "Hãy chạy train_recommender.py bằng reviews.json.gz và meta_Electronics.json.gz "
        "trước khi sử dụng số liệu cho báo cáo cuối cùng."
    )
else:
    st.success(
        f"Mô hình được huấn luyện theo Temporal Split · cutoff UTC: "
        f"{model_metadata.get('cutoff_utc', 'không rõ')} · "
        f"Train: {int(model_metadata.get('train_interactions', 0)):,} tương tác · "
        f"Test: {int(model_metadata.get('test_interactions', 0)):,} tương tác."
    )

if model_error:
    st.error(model_error)
if products_error:
    st.error(products_error)

st.sidebar.title("⚙️ Cấu hình hệ thống")
user_id_input = st.sidebar.text_input(
    "Mã người dùng (User ID)",
    value="",
    placeholder="Nhập reviewerID trong bộ dữ liệu",
)
top_k = st.sidebar.slider("Số lượng gợi ý (Top-K)", min_value=1, max_value=20, value=10)
recommend_clicked = st.sidebar.button("🚀 Gợi ý sản phẩm", type="primary", use_container_width=True)

if products_df is None:
    st.stop()

products_lookup = products_df.set_index("Item_ID", drop=False)
tab1, tab2, tab3 = st.tabs(["🎯 Gợi ý sản phẩm", "📊 Tổng quan dữ liệu", "📈 Đánh giá mô hình"])

with tab1:
    st.subheader("Gợi ý sản phẩm theo người dùng")
    if recommend_clicked:
        user_id = user_id_input.strip()
        if not user_id:
            st.warning("Vui lòng nhập User ID.")
        else:
            known_user = False
            if model is not None and hasattr(model, "trainset"):
                try:
                    model.trainset.to_inner_uid(user_id)
                    known_user = True
                except ValueError:
                    known_user = False

            if known_user:
                st.success(f"Đã tìm thấy người dùng `{user_id}`. Hệ thống dùng SVD để cá nhân hóa.")
                try:
                    with st.spinner("Đang chấm điểm các sản phẩm chưa được đánh giá..."):
                        results, elapsed, rated_count = recommend_for_known_user(
                            model, products_df, user_id, top_k
                        )
                    st.caption(f"Đã loại {rated_count:,} sản phẩm người dùng đã đánh giá trong Train.")
                    st.metric("Thời gian tạo gợi ý", f"{elapsed:.3f} giây")
                    if not results:
                        st.info("Không còn sản phẩm ứng viên phù hợp trong catalog của mô hình.")
                    else:
                        st.subheader(f"Top {len(results)} sản phẩm dành cho người dùng")
                        columns = st.columns(3)
                        for index, (item_id, estimate) in enumerate(results):
                            row = products_lookup.loc[item_id]
                            if isinstance(row, pd.DataFrame):
                                row = row.iloc[0]
                            render_product_card(row, columns[index % 3], estimate)
                except Exception as exc:
                    st.error(f"Không thể tạo gợi ý SVD: {exc}")
            else:
                st.info(
                    f"Người dùng `{user_id}` chưa xuất hiện trong Train. "
                    "Hệ thống sử dụng Popularity Baseline (User Cold-Start)."
                )
                popular = products_df.sort_values(
                    ["rating_count", "avg_rating", "Item_ID"],
                    ascending=[False, False, True],
                ).head(top_k)
                st.subheader(f"Top {len(popular)} sản phẩm phổ biến")
                columns = st.columns(3)
                for index, (_, row) in enumerate(popular.iterrows()):
                    render_product_card(row, columns[index % 3])

            st.divider()
            st.subheader("🔎 Khám phá sản phẩm ít lượt đánh giá")
            st.caption(
                "Khu vực này hiển thị sản phẩm có ít đánh giá trong dữ liệu Train; "
                "không khẳng định đây là sản phẩm mới ra mắt."
            )
            discovery = (
                products_df.sort_values(["rating_count", "avg_rating", "Item_ID"],
                                        ascending=[True, False, True])
                .head(50)
            )
            if not discovery.empty:
                discovery = discovery.sample(n=min(4, len(discovery)), random_state=42)
                columns = st.columns(4)
                for index, (_, row) in enumerate(discovery.iterrows()):
                    render_product_card(row, columns[index])
    else:
        st.info("Nhập User ID ở thanh bên và nhấn **Gợi ý sản phẩm** để bắt đầu.")

with tab2:
    st.subheader("Tổng quan dữ liệu sản phẩm")
    st.caption("Các thống kê dưới đây được tổng hợp từ tập Train, không phải dữ liệu giao dịch mua hàng.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Số sản phẩm", f"{len(products_df):,}")
    c2.metric("Tổng lượt đánh giá", f"{int(products_df['rating_count'].sum()):,}")
    c3.metric("Rating trung bình theo sản phẩm", f"{products_df['avg_rating'].mean():.3f} / 5")

    left, right = st.columns(2)
    with left:
        st.markdown("**Top 10 sản phẩm có nhiều lượt đánh giá nhất**")
        top10 = products_df.nlargest(10, "rating_count").sort_values("rating_count")
        fig, ax = plt.subplots(figsize=(8, 5))
        labels = top10["Item_Name"].astype(str).str.slice(0, 35)
        ax.barh(labels, top10["rating_count"])
        ax.set_xlabel("Số lượt đánh giá")
        ax.set_ylabel("Sản phẩm")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Phân phối điểm đánh giá trung bình theo sản phẩm**")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.hist(products_df["avg_rating"].dropna(), bins=np.arange(0.5, 6.0, 1.0), edgecolor="black")
        ax.set_xlabel("Rating trung bình của sản phẩm")
        ax.set_ylabel("Số lượng sản phẩm")
        ax.set_xticks([1, 2, 3, 4, 5])
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Bảng dữ liệu sản phẩm**")
    display_columns = [col for col in ["Item_ID", "Item_Name", "Brand", "Category", "avg_rating", "rating_count"]
                       if col in products_df.columns]
    st.dataframe(products_df[display_columns].head(100), use_container_width=True)

with tab3:
    st.subheader("Đánh giá hiệu suất mô hình")
    if model_metadata is None or model_metadata.get("split_strategy") != "global_temporal_80_20":
        st.warning(
            "Không hiển thị bảng metric cũ để tránh nhầm kết quả Random Split với kết quả "
            "Temporal Split. Hãy chạy train_recommender.py để tạo bảng mới."
        )
    elif metrics_df is None:
        st.error(metrics_error or "Không có dữ liệu metric.")
    else:
        required_metrics = {"Model", "RMSE", "MAE", "Precision@10", "Recall@10", "NDCG@10", "HitRate@10"}
        missing = required_metrics - set(metrics_df.columns)
        if missing:
            st.error("Bảng metric thiếu cột: " + ", ".join(sorted(missing)))
        else:
            st.caption(
                f"Top-K được đánh giá trên {int(model_metadata.get('topk_evaluated_users', 0)):,} người dùng; "
                f"relevance = Rating ≥ {model_metadata.get('relevance_threshold', 4.0)}; "
                f"candidate negatives/user = {model_metadata.get('negative_candidates_per_user', 500)}."
            )
            st.dataframe(metrics_df, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Sai số dự đoán (thấp hơn tốt hơn)**")
                fig, ax = plt.subplots(figsize=(8, 4))
                x = np.arange(len(metrics_df))
                width = 0.35
                ax.bar(x - width / 2, metrics_df["RMSE"], width, label="RMSE")
                ax.bar(x + width / 2, metrics_df["MAE"], width, label="MAE")
                ax.set_xticks(x)
                ax.set_xticklabels(metrics_df["Model"], rotation=15, ha="right")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with col2:
                st.markdown("**Chất lượng xếp hạng Top-10 (cao hơn tốt hơn)**")
                fig, ax = plt.subplots(figsize=(8, 4))
                for metric, marker in [("Precision@10", "o"), ("Recall@10", "s"),
                                       ("NDCG@10", "^"), ("HitRate@10", "D")]:
                    ax.plot(metrics_df["Model"], metrics_df[metric], marker=marker, label=metric)
                ax.tick_params(axis="x", rotation=15)
                ax.legend()
                ax.grid(True, linestyle="--", alpha=0.4)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            if "Training_Time_Sec" in metrics_df.columns:
                st.markdown("**Thời gian huấn luyện (giây)**")
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.bar(metrics_df["Model"], metrics_df["Training_Time_Sec"])
                ax.set_ylabel("Giây")
                ax.tick_params(axis="x", rotation=15)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
