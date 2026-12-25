import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Cấu hình thư mục và thiết bị
BASE_DIR = Path(__file__).resolve().parent
TEST_PATH = BASE_DIR / "data" / "test.csv"
MODEL_DIR = BASE_DIR / "best_model"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_NAMES = ["Tiêu cực", "Tích cực"]

# 2. Đọc dữ liệu test
print("Đang đọc dữ liệu Test...")
df = pd.read_csv(TEST_PATH, encoding="utf-8")
texts = df["text"].astype(str).tolist()
y_true = df["label"].astype(int).to_numpy()
print(f"Tổng số bình luận: {len(df)}")
print(df["label"].value_counts().sort_index())

# 3. Nạp model và tokenizer
print("\nĐang nạp CafeBERT...")
with open(MODEL_DIR / "best_model_info.json", "r", encoding="utf-8") as f:
    model_info = json.load(f)
MAX_LENGTH = model_info["max_length"]

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.to(DEVICE)
model.eval()

print("Model:", model_info["display_name"])
print("Device:", DEVICE)
print("Max length:", MAX_LENGTH)

# 4. Dự đoán nhãn và độ tin cậy cho từng bình luận
print("\nĐang dự đoán...")
all_predictions = []
all_confidences = []
BATCH_SIZE = 8
for start in range(0, len(texts), BATCH_SIZE):
    batch_texts = texts[start:start + BATCH_SIZE]
    inputs = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
        predictions = torch.argmax(probabilities, dim=-1)
        confidences = torch.max(probabilities, dim=-1).values

    all_predictions.extend(predictions.cpu().numpy().tolist())
    all_confidences.extend(confidences.cpu().numpy().tolist())
y_pred = np.array(all_predictions)
y_conf = np.array(all_confidences)
print("Hoàn thành dự đoán!")

# 5. Tính toán các chỉ số đánh giá
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

print("\nĐÁNH GIÁ MÔ HÌNH")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"Macro F1 : {f1 * 100:.2f}%")
print("\nClassification Report:")
report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=LABEL_NAMES,
    digits=4,
    zero_division=0
)
print(report)

# 6. Confusion Matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABEL_NAMES,
    yticklabels=LABEL_NAMES
)
plt.title("Confusion Matrix - CafeBERT (Test Set)")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# 7. Lưu kết quả đánh giá
metrics = {
    "model": model_info["display_name"],
    "test_samples": len(df),
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "macro_f1": float(f1),
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0
    )
}
with open(RESULT_DIR / "evaluation_report.json","w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=4)

# Lưu kết quả dự đoán từng bình luận
df["predicted_label"] = y_pred
df["confidence"] = y_conf
df.to_csv(RESULT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

print("\nĐã lưu toàn bộ kết quả vào:", RESULT_DIR)
print("- confusion_matrix.png")
print("- evaluation_report.json")
print("- test_predictions.csv")
