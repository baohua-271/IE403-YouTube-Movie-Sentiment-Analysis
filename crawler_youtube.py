import re
import csv
import argparse
import unicodedata
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR

# 1. Cấu hình thư mục
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
DEFAULT_LIMIT = 100

# 2. Trích xuất Video ID từ link YouTube. Định dạng youtube.com/watch?v=VIDEO_ID hoặc youtu.be/VIDEO_ID
def extract_video_id(url):
    try:
        parsed_url = urlparse(url)
        hostname = parsed_url.hostname
        if not hostname:
            raise ValueError("URL không hợp lệ.")
        hostname = hostname.lower()
        video_id = None
        # Trường hợp youtube.com/watch?v=...
        if hostname in ("youtube.com", "www.youtube.com", "m.youtube.com"):
            if parsed_url.path == "/watch":
                video_id = parse_qs(parsed_url.query).get("v", [None])[0]
        # Trường hợp youtu.be/...
        elif hostname in ("youtu.be", "www.youtu.be"):
            video_id = parsed_url.path.strip("/").split("/")[0]
        else:
            raise ValueError("Đây không phải link YouTube được hỗ trợ.")
        # Video ID YouTube thông thường có 11 ký tự
        if not video_id or not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
            raise ValueError("Không tìm thấy Video ID hợp lệ.")
        return video_id
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Không thể xử lý URL: {e}")

# 3. Chuyển đổi số lượt thích từ chuỗi sang số nguyên. Nếu không có giá trị, trả về 0.
def parse_likes(value):
    if value is None:
        return 0
    value = str(value).strip().replace(",", "")
    if not value:
        return 0
    try:
        return int(float(value))
    except ValueError:
        return 0

# 4. Lọc bình luận rác trước khi đưa vào mô hình AI
def rule_based_filter(comment_text):
    # Kiểm tra kiểu dữ liệu
    if not isinstance(comment_text, str):
        return "Không xác định"
    text = comment_text.strip()  # Loại bỏ khoảng trắng đầu và cuối
    # Kiểm tra chuỗi rỗng hoặc có độ dài dưới 2
    if len(text) < 2:
        return "Không xác định"
    
    # Kiểm tra ký tự không mang nội dung
    def is_non_content_char(char):
        category = unicodedata.category(char)
        return (
            category.startswith("P") or  # Nhóm dấu câu
            category.startswith("S") or  # Nhóm ký hiệu
            category.startswith("C") or  # Nhóm ký tự điều khiển
            category.startswith("M")     # Nhóm ký tự kết hợp
        )

    # Nếu tất cả ký tự đều là dấu câu, ký hiệu hoặc khoảng trắng thì loại bỏ
    if all(char.isspace() or is_non_content_char(char) for char in text):
        return "Không xác định"
    return None

# 5. Cào bình luận từ video YouTube
def crawl_comments(url, limit=DEFAULT_LIMIT):
    # Kiểm tra số lượng bình luận
    if limit <= 0:
        raise ValueError("Limit phải lớn hơn 0.")
    if limit > 1000:
        raise ValueError("Số lượng bình luận tối đa là 1000.")

    # Tách video ID
    video_id = extract_video_id(url)
    print(f"Video ID: {video_id}")
    print(f"Đang cào tối đa {limit} bình luận...")
    downloader = YoutubeCommentDownloader()
    comments = downloader.get_comments_from_url(url, sort_by=SORT_BY_POPULAR)
    results = []

    # Duyệt Generator và lấy bình luận
    for comment in comments:
        if len(results) >= limit:
            break
        text = comment.get("text", "")
        rule_label = rule_based_filter(text) # Lọc bình luận bằng Rule-based Filter
        results.append({
            "text": text,
            "likes": parse_likes(comment.get("votes")),
            "time": comment.get("time", ""),
            "sentiment": rule_label
        })
    # Thống kê kết quả lọc
    unknown_count = sum(1 for comment in results if comment["sentiment"] == "Không xác định")
    valid_count = len(results) - unknown_count
    print(f"Bình luận hợp lệ: {valid_count}")
    print(f"Bình luận bị lọc: {unknown_count}")
    return results

# 6. Lưu bình luận vào file CSV
def save_to_csv(comments, video_id):
    if not comments:
        return None
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULT_DIR / f"{video_id}_comments.csv"

    with open(
        output_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["text", "likes", "time", "sentiment"])
        writer.writeheader()
        writer.writerows(comments)
    return output_path

# 7. Hàm main để chạy chương trình
def main():
    parser = argparse.ArgumentParser(description="YouTube Comment Crawler")
    parser.add_argument("url", help="Link video YouTube")
    parser.add_argument("-n", "--limit", type=int, default=DEFAULT_LIMIT, help="Số bình luận cần cào (mặc định 100, tối đa 1000)")
    args = parser.parse_args()

    try:
        comments = crawl_comments(args.url, args.limit)
        video_id = extract_video_id(args.url)
        print(f"\nĐã thu thập {len(comments)} bình luận.")
        # Hiển thị một số bình luận mẫu
        for i, comment in enumerate(comments[:10], 1):
            print(f"\nBình luận {i}:")
            print("Text:", comment["text"])
            print("Likes:", comment["likes"])
            print("Time:", comment["time"])
        # Lưu CSV
        output_path = save_to_csv(comments, video_id)
        if output_path:
            print("\nĐã lưu dữ liệu tại:", output_path)

    except ValueError as e:
        print("Lỗi đầu vào:", e)

    except Exception as e:
        print("Không thể cào bình luận.")
        print("Nguyên nhân:", e)

if __name__ == "__main__":
    main()