---
id: harness
title: Harness, bộ nhớ và agent tự cải tiến
part: 7
level: 3
minutes: 40
prereq: agent
---
**Agent = model + harness.** Harness là toàn bộ phần mềm quanh model: chỉ dẫn, công cụ, quản lý ngữ cảnh, bộ nhớ, vòng lặp, kiểm tra, quyền. Cùng một model, harness khác nhau cho kết quả khác nhau rõ rệt, nên năm 2026 nó thành đối tượng nghiên cứu riêng.

## Sáu khối

| Khối | Câu hỏi thiết kế |
|---|---|
| Vòng lặp | dừng khi nào? tối đa bao nhiêu bước, tiền? |
| Công cụ | ít mà mạnh (bash, sửa file, tìm) hay nhiều mà hẹp? |
| Ngữ cảnh | giữ gì, tóm tắt gì, khi nào? |
| Bộ nhớ | ghi gì ra ngoài, tìm lại thế nào? |
| Kiểm chứng | test, lint, agent soát lại |
| Quyền | hộp cát, phê duyệt, nhật ký |

## Quản lý ngữ cảnh dài hơi

- **Nén** khi gần đầy: giữ mục tiêu, quyết định, lỗi đã gặp, việc còn lại; bỏ kết quả công cụ thô.
- **File kế hoạch** ngoài ngữ cảnh: đọc lại sau khi nén.
- **Agent con**: đọc 50 file, trả về nửa trang.
- **Nạp dần** (skill): chỉ để tên và mô tả trong ngữ cảnh, đọc phần thân khi cần.

```python
def cost(turns, obs=2000, out=300, base=4000, keep=None, cached=.1):
    """Total input tokens billed when each turn resends the history (cached prefix is cheaper)."""
    total, hist = 0., base
    for t in range(turns):
        total += hist * cached + (obs if t else 0) * (1 - cached); hist += obs + out
        if keep and hist > keep: hist = base + 3000; total += hist            # compaction rewrites the prefix: full price once
    return total
for n in (10, 50, 200): print(f"{n:3d} turns: no cache {cost(n, cached=1.) / 1e6:6.2f}M   cache {cost(n) / 1e6:5.2f}M   cache + compaction at 60k {cost(n, keep=60000) / 1e6:5.2f}M input-token equivalents")
```

::play ctxcost::

Không cache thì chi phí tăng theo **bình phương** số lượt.

## Bộ nhớ: lưu ở đâu?

| Nền | Mạnh khi | Yếu khi |
|---|---|---|
| Văn bản thô + tìm kiếm | hỏi lại sự việc | nhiều nhiễu |
| Sự thật đã rút gọn (Mem0) | sở thích người dùng | mất chi tiết |
| Đồ thị thời gian (Zep) | sự thật thay đổi | tốn khi ghi |
| File Markdown | agent lập trình, người đọc được | phình to |
| Trọng số | kỹ năng ổn định | khó sửa, khó xóa |

Đánh giá 11 phương pháp trong cùng một harness (arXiv [2608.15008](https://arxiv.org/abs/2608.15008)) cho thấy **không nền nào thắng mọi nơi**: tìm rộng giúp hỏi đáp dài hơi, nhưng tìm quá nhiều lại hại việc ra quyết định tuần tự. Benchmark: LoCoMo, LongMemEval.

**Bốn thao tác phải có**: thêm, sửa, **xóa**, bỏ qua. Mỗi mục nên ghi nguồn và ngày. Bộ nhớ cũng là đường tấn công: nội dung độc được ghi hôm nay sẽ chạy ở phiên sau.

## Tự cải tiến

Vòng lặp: chạy → chấm → tìm nguyên nhân → sửa → **giữ nếu thật sự tốt hơn**. Khác nhau ở thứ bị sửa:

1. **Lời nhắc** (GEPA, DSPy). 2. **Bộ nhớ, kỹ năng** (Reflexion, Voyager). 3. **Mã của harness** (ADAS, Darwin Gödel Machine, HSI). 4. **Trọng số** ([[rl-agent]]). 5. **Chính quy trình cải tiến** (cải tiến đệ quy).

```python
import numpy as np
rng = np.random.default_rng(0)
def improve(n_eval, holdout, rounds=40):
    true, reported = .50, .50
    for _ in range(rounds):
        cand = np.clip(true + rng.normal(-.01, .03), 0, 1)                    # most edits do nothing or hurt
        a, b = rng.binomial(n_eval, true) / n_eval, rng.binomial(n_eval, cand) / n_eval
        if holdout: ok = b - a > 1.64 * (2 * .25 / n_eval) ** .5              # require a gain beyond noise
        else: ok = b > reported                                               # "new best score!"
        if ok: true, reported = cand, b
    return true, reported
for n, h in ((30, False), (30, True), (1000, True)): t, r = np.mean([improve(n, h) for _ in range(400)], 0); print(f"eval size {n:4d}, {'significance test' if h else 'keep best score  '}: claimed {r:.2f}, truly {t:.2f}")
```

Bộ chấm nhỏ cộng với "giữ điểm cao nhất" tạo ra tiến bộ **ảo**. Chỉ thêm kiểm định cũng **chưa đủ** khi bộ chấm có 30 câu: thử 40 lần thì vài lần "có ý nghĩa" do may, và điểm báo cáo chính là điểm đã được chọn. Cần bộ chấm lớn, rồi đo lại bản cuối trên tập **chưa từng dùng để chọn**. Hai giới hạn luôn còn: chất lượng tín hiệu chấm, và năng lực của model nền.

> **Rủi ro:** agent tự sửa có thể tối ưu lách bộ chấm, tự nới quyền, hoặc làm yếu bước kiểm tra. Để bộ chấm, quyền và nhật ký **ngoài tầm sửa** của nó.

::more Train harness và model cùng nhau::

Harness tốt cho model này có thể dở với model kia. **HarnessForge** ([Chen 2026](https://arxiv.org/abs/2606.01779)) coi cặp (harness, model) là một thứ để tối ưu: lỗi nào do cấu trúc thì sửa harness, rồi train model cho quen với harness mới. **SWE-MeM** ([Gao 2026](https://arxiv.org/abs/2606.28434)) làm vậy với riêng bộ nhớ: cho agent một công cụ nén lịch sử và dùng RL để nó tự học nén **khi nào, phần nào**, thay vì luật cứng "đầy 80% thì tóm tắt".

::end::

## So harness cho công bằng

Cùng model, cùng ngân sách token, nhiều lần chạy, báo cáo cả chi phí. Điểm benchmark agent luôn là của **cặp** (model, harness).

```quiz
Q: Harness gồm những gì?
A: Mọi thứ quanh model: chỉ dẫn, công cụ, quản lý ngữ cảnh, bộ nhớ, vòng lặp điều khiển, kiểm chứng và quyền.
Q: Vì sao chi phí agent không cache tăng theo bình phương số lượt?
A: Mỗi lượt gửi lại toàn bộ lịch sử, mà lịch sử dài thêm sau mỗi lượt.
Q: Vì sao "giữ điểm cao nhất" trong vòng tự cải tiến gây ảo tưởng?
A: Với bộ chấm nhỏ, điểm cao nhất phần lớn do may mắn; cần kiểm định và tập kiểm tra riêng.
```
