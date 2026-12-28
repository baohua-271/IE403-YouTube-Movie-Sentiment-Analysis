import pandas as pd
import streamlit as st
from pathlib import Path
import json

# Import các hàm từ file có sẵn
from crawler_youtube import crawl_comments, extract_video_id
from inference import load_model, predict_sentiment, save_results

# --- BƯỚC 1: KHỞI TẠO & CẤU HÌNH TRANG WEB ---
st.set_page_config(
    page_title="HỆ THỐNG PHÂN TÍCH CẢM XÚC BÌNH LUẬN PHIM YOUTUBE",
    page_icon="🎬",
    layout="centered",
)

# Cache mô hình CafeBERT để không phải nạp lại mỗi lần bấm nút
@st.cache_resource
def get_cached_model():
    return load_model()

# --- BƯỚC 2: TIÊU ĐỀ & THANH CHỌN SỐ LƯỢNG ---
st.title("PHÂN TÍCH CẢM XÚC BÌNH LUẬN YOUTUBE")
st.markdown(
    "Dán đường dẫn (URL) video phim tiếng Việt trên YouTube để tự động "
    "thu thập bình luận và đánh giá phản ứng của khán giả."
)
st.divider()

# --- BƯỚC 3: Ô NHẬP LIỆU & TÙY CHỌN ---
youtube_url = st.text_input(
    label="Nhập link video YouTube:",
    placeholder="Ví dụ: https://www.youtube.com/watch?v=...",
)

# Ngài nào chỉnh số lượng min / max
limit = st.slider(
    label="Số lượng bình luận tối đa cần cào:",
    min_value=10,
    max_value=300,
    value=300,
    step=10,
)

analyze_btn = st.button(
    "BẮT ĐẦU PHÂN TÍCH", type="primary", width='stretch'
)

# --- BƯỚC 4: XỬ LÝ TIẾN TRÌNH & HIỂN THỊ KẾT QUẢ ---
if analyze_btn:
    if not youtube_url.strip():
        st.warning("Vui lòng dán một đường dẫn YouTube hợp lệ trước khi bắt đầu!")
    else:
        try:
            # 1. Kiểm tra link và lấy Video ID
            video_id = extract_video_id(youtube_url.strip())
            progress_bar = st.progress(0, text="Đang khởi tạo hệ thống...")

            # 2. Cào dữ liệu từ YouTube
            with st.spinner(f"Đang cào tối đa {limit} bình luận từ YouTube..."):
                comments = crawl_comments(youtube_url.strip(), limit=limit)
                if not comments:
                    st.error("Không tìm thấy bình luận nào hoặc video đã tắt bình luận.")
                    st.stop()
                progress_bar.progress(45, text="Đã thu thập xong bình luận. Đang nạp mô hình CafeBERT...")

            # 3. Nạp mô hình & phân tích các bình luận hợp lệ (chưa bị lọc rác)
            valid_indices = [i for i, c in enumerate(comments) if c["sentiment"] is None]
            
            with st.spinner("AI đang phân loại cảm xúc (Tích cực / Tiêu cực)..."):
                if valid_indices:
                    tokenizer, model, max_length = get_cached_model()
                    valid_texts = [comments[i]["text"] for i in valid_indices]
                    predictions = predict_sentiment(valid_texts, tokenizer, model, max_length)
                    
                    for idx, pred in zip(valid_indices, predictions):
                        comments[idx]["sentiment"] = pred["sentiment"]
                        comments[idx]["confidence"] = pred["confidence"]

                # Gán confidence None cho bình luận bị rule_based_filter lọc
                for c in comments:
                    if c["sentiment"] == "Không xác định":
                        c["confidence"] = None

                # Lưu kết quả ra file CSV giống inference.py
                output_path = save_results(comments, video_id)
                progress_bar.progress(100, text="Hoàn tất phân tích!")

            st.success(f"Quá trình phân tích đã hoàn thành! Đã lưu file tại `{output_path}`")

            # --- BƯỚC 5: HIỂN THỊ KẾT QUẢ THẬT ---
            df = pd.DataFrame(comments)
            total = len(df)
            pos_count = (df["sentiment"] == "Tích cực").sum()
            neg_count = (df["sentiment"] == "Tiêu cực").sum()
            unk_count = (df["sentiment"] == "Không xác định").sum()

            st.subheader("Tổng quan cảm xúc khán giả")
            col1, col2, col3 = st.columns(3)
            col1.metric(
                label="Tích cực",
                value=f"{pos_count / total * 100:.1f}%",
                delta=f"{pos_count} bình luận",
            )
            col2.metric(
                label="Tiêu cực",
                value=f"{neg_count / total * 100:.1f}%",
                delta=f"{neg_count} bình luận",
                delta_color="inverse",
            )
            col3.metric(
                label="Không xác định (Lọc rác)",
                value=f"{unk_count / total * 100:.1f}%",
                delta=f"{unk_count} bình luận",
                delta_color="off",
            )

            # Hiển thị biểu đồ cột đơn giản
            st.bar_chart(df["sentiment"].value_counts())

            # Hiển thị bảng chi tiết toàn bộ bình luận
            with st.expander("Xem toàn bộ chi tiết bình luận"):
                st.dataframe(df, width='stretch')

            # Nút tải file CSV kết quả về máy
            # csv_data = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            # st.download_button(
            #    label="Tải xuống kết quả (.CSV)",
            #    data=csv_data,
            #    file_name=f"{video_id}_sentiment.csv",
            #    mime="text/csv",
            #)

        except ValueError as e:
            st.error(f"Lỗi đầu vào: {e}")
        except Exception as e:
            st.error(f"Đã xảy ra lỗi trong quá trình xử lý: {e}")

# --- (TÙY CHỌN) HIỂN THỊ KẾT QUẢ ĐÁNH GIÁ TỪ evaluate_model.py NẾU CÓ ---
result_dir = Path(__file__).resolve().parent / "results"
eval_json = result_dir / "evaluation_report.json"
cm_image = result_dir / "confusion_matrix.png"

if eval_json.exists() or cm_image.exists():
    st.divider()
    with st.expander("Xem độ chính xác của mô hình CafeBERT (từ evaluate_model.py)"):
        if eval_json.exists():
            with open(eval_json, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
            c2.metric("Precision", f"{metrics['precision_macro']*100:.2f}%")
            c3.metric("Recall", f"{metrics['recall_macro']*100:.2f}%")
            c4.metric("Macro F1", f"{metrics['macro_f1']*100:.2f}%")
        if cm_image.exists():
            st.image(str(cm_image), caption="Confusion Matrix - CafeBERT (Test Set)", use_container_width=True)