# NLP Foundation

Khóa học tương tác về NLP và LLM, từ đếm từ đến các mô hình cuối năm 2026, rồi đến cách ứng dụng và triển khai. Song ngữ Việt – Anh. ([English](README.md))

**Bắt đầu:** mở `index.html` bằng trình duyệt. Không cần cài đặt hay máy chủ.

| Bạn muốn | Vào đâu |
|---|---|
| Học theo thứ tự | Trang chủ, bấm "Bắt đầu": lộ trình cốt lõi 52 bài. Các bài khác nằm trong "Đọc thêm" |
| Nghịch để hiểu | Playground |
| Tra một kỹ thuật, xem nó sinh ra từ đâu | Bản đồ kỹ thuật |
| Tra một model | Danh mục model |
| Nhớ lâu | Đánh dấu "đã học", rồi vào Ôn tập mỗi ngày |
| Tra chữ viết tắt | Chạm hoặc rê chuột vào chữ có gạch chấm trong bài; danh sách đầy đủ ở mục Chữ viết tắt |
| Biết tuần này có gì mới | Mới cập nhật |

Code trong bài sửa được và chạy ngay trong trình duyệt. Lần chạy đầu cần mạng để tải Python (khoảng 15 MB); phần còn lại dùng được khi không có mạng. Tiến độ và code đã sửa lưu trong trình duyệt của bạn.

## Tự cập nhật

```
python tools/update.py
```

Lệnh này quét arXiv, Hugging Face và khoảng 20 blog kỹ thuật (Lilian Weng, Raschka, vLLM, Anthropic, Qdrant…), xếp bài mới vào từng bài học theo từ khóa, và liệt kê những **tên mới mà khóa học chưa có**. Nó không tự viết bài giảng: bài giảng cần người hoặc Claude đọc và kiểm chứng.

- **Tự chạy trên GitHub:** đẩy repo lên GitHub, tệp `.github/workflows/update.yml` sẽ chạy mỗi sáng.

## Sửa và thêm nội dung

Bài học là Markdown trong `content/vi` và `content/en`; phần dẫn (câu hỏi, nối bài, lời thường, điều cần nhớ) ở `content/guide`; hình ở `site/fig-lessons.js`; danh mục là tệp chữ trong `catalog`. Sửa xong chạy:

```
python tools/build.py          # dựng lại trang
python tools/check.py          # chạy mọi đoạn code, kiểm tra liên kết
python tools/check.py --refs   # đối chiếu mã arXiv với tiêu đề bài báo
python tools/sources.py        # gom lại danh sách nguồn trong README.md
node tools/test_site.mjs       # mở mọi trang và playground trong Chrome
node tools/test_site.mjs fig   # soi mọi hình: chữ tràn khung hoặc đè nhau
```

Cần Python 3.10+ và `numpy` để chạy `check.py`; Node 22+ và Chrome hoặc Edge để chạy `test_site.mjs`.

## Đáng tin đến đâu?

Mọi đoạn code đều được chạy thử, mã arXiv được đối chiếu với tiêu đề. Phần giải thích do Claude viết và tự kiểm tra, chưa có chuyên gia thẩm định: gặp chỗ quan trọng, hãy mở bài báo gốc. Playground dùng số minh họa, có ghi rõ khi là giả lập.

Số liệu model 2026 lấy từ [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/) của Sebastian Raschka và [OpenRouter](https://openrouter.ai/models). Giá, thông số phần cứng và lệnh trong Phần 9 đúng vào cuối tháng 12/2026: kiểm lại trước khi dùng.

Phần nào hiện sẵn, phần nào nằm trong "Đọc thêm" được khai báo ở `catalog/core.txt` và bằng cặp dòng `::more Tiêu đề::` … `::end::` trong bài. Danh sách đầy đủ các nguồn: xem [README.md](README.md#sources).
