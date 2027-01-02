# NLP Foundation

Khóa học tương tác về NLP và LLM, từ đếm từ đến các mô hình cuối năm 2026, rồi đến cách ứng dụng và triển khai. Song ngữ Việt – Anh. ([English](README.md))

**Bắt đầu:** mở `index.html` bằng trình duyệt. Không cần cài đặt hay máy chủ.

| Bạn muốn | Vào đâu |
|---|---|
| Học theo thứ tự | Trang chủ, bấm "Bắt đầu": lộ trình cốt lõi. Các bài khác nằm trong "Đọc thêm" |
| Nghịch để hiểu | Playground |
| Tra một kỹ thuật, xem nó sinh ra từ đâu | Bản đồ kỹ thuật |
| Tra một model | Danh mục model |
| Nhớ lâu | Đánh dấu "đã học", rồi vào Ôn tập mỗi ngày |
| Tra chữ viết tắt | Chạm hoặc rê chuột vào chữ có gạch chấm trong bài; danh sách đầy đủ ở mục Chữ viết tắt |
| Biết tuần này có gì mới | Mới cập nhật |

Code trong bài sửa được và chạy ngay trong trình duyệt. Lần chạy đầu cần mạng để tải Python (khoảng 15 MB); phần còn lại dùng được khi không có mạng. Tiến độ, code đã sửa và ghi chú lưu trong trình duyệt của bạn.

**Học trên điện thoại:** trang web cài được như một ứng dụng và học được khi mất mạng.

1. Trên GitHub, vào Settings > Pages của repo, đặt Source là "GitHub Actions" (chỉ làm một lần). Từ đó mỗi lần push lên `master` và mỗi lần bot cập nhật, trang được đăng lại.
2. Trên điện thoại, mở `https://<tên tài khoản>.github.io/<tên repo>/`.
3. iPhone: trong Safari bấm Chia sẻ, rồi "Thêm vào MH chính". Android: trong Chrome mở menu ⋮, rồi "Cài đặt ứng dụng". Với iPhone, hãy cài trước khi bắt đầu học, vì tiến độ trong Safari không chuyển sang ứng dụng.

Chạy một đoạn code khi có mạng, sau đó Python cũng chạy được khi mất mạng. Tiến độ lưu riêng trên từng máy; muốn chuyển thì dùng "Tải bản sao lưu" và "Nhập bản sao lưu" ở trang "Ghi chú, xem lại".

**Ghi chú:** bôi đen một đoạn trong bài, hoặc bấm “☆ Lưu” cạnh tên mục, để giữ lại xem sau và viết thêm ghi chú. Mục “Ghi chú, xem lại” ở thanh bên gom tất cả, có tìm kiếm, đánh dấu “Đã nắm”, xuất Markdown và tải bản sao lưu. Xóa dữ liệu trình duyệt là mất ghi chú, nên thỉnh thoảng hãy tải bản sao lưu.

## Tự cập nhật

```
python tools/update.py
```

Lệnh này quét arXiv, Hugging Face và khoảng 20 blog kỹ thuật (Lilian Weng, Raschka, vLLM, Anthropic, Qdrant…), xếp bài mới vào từng bài học theo từ khóa, và liệt kê những **tên mới mà khóa học chưa có**. Nó không tự viết bài giảng: bài giảng cần người hoặc Claude đọc và kiểm chứng.

### Bot chạy mỗi ngày

`.github/workflows/update.yml` được đặt lịch 5:30 sáng giờ Việt Nam (GitHub có thể chạy trễ vài giờ). Bot quét bài mới, chạy `check.py`, rồi commit `catalog/radar.json` và `site/data.js` lên `master`. Nó **không sửa bài học**.

- Chạy ngay: trên GitHub, mở **Actions → Cập nhật khóa học → Run workflow**.
- Tắt: cũng ở trang đó, menu **⋯ → Disable workflow**.

### Đưa kiến thức mới vào bài học (tự làm, 1–2 tuần một lần)

1. Lấy danh sách mới của bot: `git pull --no-rebase`
2. Mở Claude Code trong thư mục repo này và gõ `/cap-nhat`. Claude đọc bài mới, kiểm chứng nguồn, sửa bài Việt và Anh, chạy kiểm tra, rồi báo đã thêm gì.
3. Đọc lại phần thay đổi (`git diff`). Kiểm tra tự động không bắt được kiến thức sai.
4. Commit rồi `git push`.

Lệnh `/cap-nhat` nằm ở `.claude/commands/cap-nhat.md`. Thư mục này bị `.gitignore` bỏ qua nên **chỉ có trên máy đã tạo nó**; sang máy khác thì chép tệp đó theo. Danh sách giữ tối đa 500 bài báo trong 60 ngày và bài blog trong một năm, nên đừng để quá lâu.

### Khi `git push` bị từ chối

Bot đã commit trước bạn. Chạy `git pull --no-rebase` rồi push lại. Nếu `site/data.js` xung đột, đừng sửa tay, hãy dựng lại:

```
git checkout --ours site/data.js
python tools/build.py
git add site/data.js
git commit --no-edit
git push
```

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
