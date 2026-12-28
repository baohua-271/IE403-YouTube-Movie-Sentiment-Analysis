# 🎬 Hệ Thống Phân Tích và Phân Loại Cảm Xúc Bình Luận Phim Tiếng Việt Trên YouTube (IE403)

Ứng dụng Web tương tác cho phép thu thập tự động bình luận dưới các video/trailer phim tiếng Việt trên YouTube, chuẩn hóa ngôn ngữ mạng (teencode, emoji) và phân loại sắc thái cảm xúc (**Tích cực**, **Tiêu cực**, **Không xác định**) theo thời gian thực bằng mô hình học sâu **CafeBERT**.

---

## 👥 Thành Viên Nhóm Thực Hiện (5 Thành Viên)

- **Môn học:** Khai thác dữ liệu truyền thông (IE403)
- **Giảng viên hướng dẫn:** TS. Nguyễn Văn Kiệt

| STT | Vai trò              | Họ và tên          | MSSV     | Nhiệm vụ chính                                                               |
| :-: | :------------------- | :----------------- | :------- | :--------------------------------------------------------------------------- |
|  1  | **Project Lead**     | Hứa Gia Bảo        | 23520099 | Lập kế hoạch, đề cương, kiểm thử toàn trình và tổng hợp báo cáo              |
|  2  | **Data Engineer**    | Phạm Đức Sơn       | 23521359 | Khảo sát ViMovieABSA, xây dựng `clean_data.py`, chia tập Train/Val/Test      |
|  3  | **AI/ML Engineer 1** | Hồ Anh Quốc        | 23521300 | Huấn luyện & đối sánh 3 mô hình (CafeBERT, PhoBERT-base, ViSoBERT)           |
|  4  | **AI/ML Engineer 2** | Phan Thế Thanh Sơn | 23521364 | Đánh giá tập Test, viết `crawler_youtube.py`, `inference.py` và test thực tế |
|  5  | **Web Developer**    | Ngô Chấn Phong     | 23521166 | Xây dựng giao diện Web Streamlit (`app.py`) và trực quan hóa Dashboard       |

---

## 📂 Cấu Trúc Thư Mục Dự Án

    IE403-YouTube-Movie-Sentiment-Analysis/
    ├── best_model/                 # Chứa trọng số CafeBERT đã fine-tune (Tải từ Google Drive)
    │   ├── best_model_info.json
    │   ├── config.json
    │   ├── model.safetensors
    │   ├── tokenizer.json
    │   └── tokenizer_config.json
    ├── data/                       # Dữ liệu huấn luyện và kiểm thử (ViMovieABSA)
    ├── results/                    # Kết quả đánh giá (Confusion Matrix, Classification Report)
    ├── app.py                      # Giao diện Web Dashboard bằng Streamlit
    ├── clean_data.py               # Pipeline tiền xử lý tiếng Việt 7 bước (Teencode + Emoji)
    ├── crawler_youtube.py          # Module bóc tách Video ID, cào bình luận & Rule-based Filter
    ├── evaluate_model.py           # Đánh giá hiệu năng mô hình trên tập Test
    ├── inference.py                # Module suy luận Batch Inference & tính Confidence Score
    ├── train_model.ipynb           # Notebook huấn luyện mô hình trên Google Colab GPU
    ├── requirements.txt            # Danh sách thư viện Python cần thiết
    └── README.md                   # Tài liệu hướng dẫn cài đặt và sử dụng

---

## ⚙️ Hướng Dẫn Cài Đặt và Chạy Ứng Dụng Web

### Bước 1: Clone mã nguồn về máy

Mở Terminal / Command Prompt và chạy lệnh sau:

    git clone https://github.com/baohua-271/IE403-YouTube-Movie-Sentiment-Analysis.git

    cd IE403-YouTube-Movie-Sentiment-Analysis

### Bước 2: Tạo môi trường ảo và cài đặt thư viện cần thiết

Khuyến nghị sử dụng **Python 3.10+**:

    # Tạo môi trường ảo
    python -m venv venv

    # Kích hoạt môi trường ảo (trên Windows):
    venv\Scripts\activate

    # Kích hoạt môi trường ảo (trên macOS / Linux):
    source venv/bin/activate

    # Cài đặt toàn bộ thư viện từ file requirements.txt
    pip install -r requirements.txt

### Bước 3: Tải trọng số mô hình đã huấn luyện (`best_model/`)

Do dung lượng trọng số mô hình CafeBERT (~2.14 GB) vượt quá giới hạn lưu trữ 100 MB của GitHub, vui lòng tải thư mục `best_model` tại liên kết bên dưới và đặt vào thư mục gốc của dự án:

- 🔗 **Link tải `best_model/` (Google Drive):** https://drive.google.com/drive/folders/16grFAfkc4lY03OSzYRIfmRaEuKzwF5YP?usp=drive_link

_(Lưu ý: Đảm bảo bên trong thư mục `best_model/` có đầy đủ 5 tệp: `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `best_model_info.json`)._

### Bước 4: Khởi chạy ứng dụng Web Streamlit

Tại thư mục gốc chứa tệp `app.py`, chạy lệnh:

    streamlit run app.py

Sau khi khởi chạy thành công, trình duyệt sẽ tự động mở giao diện ứng dụng tại địa chỉ:

- 🌐 **Local URL:** `http://localhost:8501`

---

## 📊 Kết Quả Thực Nghiệm Nổi Bật

- **Mô hình tối ưu:** `uitnlp/CafeBERT` (Fine-tuned trên 7,354 mẫu sạch từ bộ dữ liệu **ViMovieABSA**).
- **Hiệu năng trên tập Test độc lập (736 mẫu):**
  - **Accuracy:** `92.26%` | **Macro F1-Score:** `92.17%` | **Precision:** `92.01%` | **Recall:** `92.46%`
- **Thử nghiệm thực tế trên 300 bình luận Trailer phim _"Lật Mặt 7: Một Điều Ước"_:**
  - 🟢 **Tích cực:** 237 bình luận (`79.0%`)
  - 🔴 **Tiêu cực:** 61 bình luận (`29.0%`)
  - ⚪ **Không xác định (Lọc nhiễu):** 2 bình luận (`0.7%`)
