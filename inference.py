
import json
import csv
import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from crawler_youtube import crawl_comments, extract_video_id

# 1. Cấu hình thư mục và thiết bị
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "best_model"
RESULT_DIR = BASE_DIR / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_NAMES = ["Tiêu cực", "Tích cực"]
BATCH_SIZE = 8
MAX_LENGTH = 128

# 2. Nạp mô hình và tokenizer
def load_model():
    print("Đang tải mô hình CafeBERT...")
    info_path = MODEL_DIR / "best_model_info.json"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            model_info = json.load(f)
        max_length = model_info["max_length"]
    else:
        max_length = MAX_LENGTH

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.to(DEVICE)
    model.eval()

    print("Đã tải mô hình thành công.")
    print(f"Thiết bị sử dụng: {DEVICE}")
    print(f"Max Length: {max_length}")
    return tokenizer, model, max_length

# 3. Hàm dự đoán cảm xúc cho danh sách bình luận
def predict_sentiment(texts, tokenizer, model, max_length):
    if not texts:
        return []
    predictions = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)
            # Lấy xác suất cao nhất và nhãn tương ứng
            confidences, predicted_labels = torch.max(probabilities, dim=1)

        predicted_labels = predicted_labels.cpu().tolist()
        confidences = confidences.cpu().tolist()
        # Lưu kết quả dự đoán
        for label, confidence in zip(predicted_labels, confidences):
            predictions.append({
                "sentiment": LABEL_NAMES[label],
                "confidence": round(confidence, 4)
            })
    return predictions

# 4. Dự đoán cảm xúc bình luận từ video YouTube
def analyze_youtube_video(url, limit=300):
    # Cào bình luận và lọc bằng Rule-based Filter
    comments = crawl_comments(url, limit)
    if not comments:
        print("Không có bình luận để phân tích.")
        return []
    # Xác định những bình luận hợp lệ
    valid_indices = [index for index, comment in enumerate(comments) if comment["sentiment"] is None]
    if valid_indices:
        valid_texts = [comments[index]["text"] for index in valid_indices] # Lấy nội dung
        tokenizer, model, max_length = load_model()  # Nạp mô hình
        # Dự đoán cảm xúc
        predictions = predict_sentiment(
            valid_texts,
            tokenizer,
            model,
            max_length
        )
        # Gắn kết quả dự đoán vào bình luận ban đầu
        for index, prediction in zip(valid_indices, predictions):
            comments[index]["sentiment"] = prediction["sentiment"]
            comments[index]["confidence"] = prediction["confidence"]
    # Gán confidence None cho bình luận bị lọc
    for comment in comments:
        if comment["sentiment"] == "Không xác định":
            comment["confidence"] = None
    return comments

# 5. Lưu kết quả phân tích vào file CSV
def save_results(comments, video_id):
    if not comments:
        return None
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULT_DIR / f"{video_id}_sentiment.csv"
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "text",
                "likes",
                "time",
                "sentiment",
                "confidence"
            ]
        )
        writer.writeheader()
        writer.writerows(comments)
    return output_path

# 6. Hàm main để chạy chương trình
def main():
    parser = argparse.ArgumentParser(description="YouTube Sentiment Analysis")
    parser.add_argument("url", help="Link video YouTube")
    parser.add_argument(
        "-n", "--limit",
        type=int,
        default=300,
        help="Số bình luận cần phân tích (mặc định 300)"
    )
    args = parser.parse_args()
    try:
        # Phân tích bình luận
        comments = analyze_youtube_video(args.url, args.limit)
        if not comments:
            return
        video_id = extract_video_id(args.url)
        # Thống kê kết quả
        positive_count = sum(1 for c in comments if c["sentiment"] == "Tích cực")
        negative_count = sum(1 for c in comments if c["sentiment"] == "Tiêu cực")
        unknown_count = sum(1 for c in comments if c["sentiment"] == "Không xác định")
        print("\n========== Kết quả phân tích ==========")
        print("Tổng bình luận:", len(comments))
        print("Tích cực:", positive_count)
        print("Tiêu cực:", negative_count)
        print("Không xác định:", unknown_count)

        # Hiển thị một số bình luận mẫu
        for i, comment in enumerate(comments[:10], 1):
            print(f"\nBình luận {i}:")
            print("Text:", comment["text"])
            print("Likes:", comment["likes"])
            print("Time:", comment["time"])
            print("Sentiment:", comment["sentiment"])
            print("Confidence:", comment["confidence"])

        # Lưu kết quả
        output_path = save_results(comments, video_id)
        if output_path:
            print("\nĐã lưu kết quả tại:", output_path)

    except ValueError as e:
        print("Lỗi đầu vào:", e)

    except Exception as e:
        print("Không thể thực hiện phân tích.")
        print("Nguyên nhân:", e)

if __name__ == "__main__":
    main()