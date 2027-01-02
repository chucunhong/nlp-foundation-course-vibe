---
id: diffusion-lm
title: Mô hình ngôn ngữ khuếch tán
part: 4
level: 3
minutes: 40
prereq: ho-model
---
GPT viết từng chữ từ trái sang phải. Mô hình khuếch tán viết **như điền ô chữ**: bắt đầu từ một dãy toàn ô trống, mỗi bước điền nhiều ô cùng lúc ở bất kỳ đâu.

## Khuếch tán cho chữ

Với ảnh, nhiễu là số Gauss. Với chữ rời rạc, nhiễu tự nhiên nhất là **che token**:

- **Đi xuôi (phá)**: chọn $t\sim U(0,1)$, che mỗi token với xác suất $t$.
- **Đi ngược (khôi phục)**: Transformer **không có causal mask** đoán các token bị che.

$$\mathcal L=-\mathbb E_{t,x_t}\left[\frac1t\sum_{i:\,x_{t,i}=\text{[MASK]}}\log p_\theta(x_{0,i}\mid x_t)\right]$$

::math::
**Nghĩa.** Che ngẫu nhiên một phần câu, rồi phạt model theo $-\log$ xác suất nó gán cho **chữ thật** ở mỗi ô bị che. $t$ là tỉ lệ che, $x_0$ là câu gốc, $x_t$ là câu đã che.

**Vì sao.** Che ít thì có ít ô để chấm, tổng loss tự nhiên nhỏ. Chia cho $t$ để quy về "như thể chấm cả câu", nhờ vậy các mức che so được với nhau.

**Ví dụ.** Câu 10 chữ, mỗi ô bị phạt 1. Che 50%: 5 ô, $5/0{,}5=10$. Che 20%: 2 ô, $2/0{,}2=10$. Cùng một mức giỏi cho cùng một loss.
::endmath::

Đây chính là BERT với tỉ lệ che thay đổi từ 0 đến 100%. Hệ số $1/t$ biến loss thành cận trên của negative log-likelihood, nên nó là mô hình sinh đúng nghĩa.

::play diffusion::

## Sinh chữ

Bắt đầu từ toàn `[MASK]`. Mỗi bước: đoán mọi ô, **giữ các ô tự tin nhất**, che lại phần còn lại, lặp. Số bước ít hơn số token thì nhanh hơn tự hồi quy.

```python
import numpy as np
rng = np.random.default_rng(0)
corpus = ["tôi ăn cơm ngon", "tôi ăn phở ngon", "tôi uống trà nóng", "bạn uống trà nóng", "bạn ăn cơm ngon"]
data = [s.split() for s in corpus]; vocab = sorted({w for s in data for w in s}); M = None

def denoiser(x):
    """Ideal denoiser for this tiny corpus: average over all sentences consistent with the visible words."""
    ok = [s for s in data if all(a is M or a == b for a, b in zip(x, s))] or data
    return [{w: sum(s[i] == w for s in ok) / len(ok) for w in {s[i] for s in ok}} for i in range(len(x))]

def generate(n=4, steps=4, verbose=False):
    x = [M] * n
    for step in range(steps):
        P = denoiser(x); cand = []
        for i in range(n):
            if x[i] is M:
                w = rng.choice(list(P[i]), p=list(P[i].values())); cand.append((P[i][w], i, str(w)))
        reveal = int(np.ceil(len(cand) / (steps - step)))
        for _, i, w in sorted(cand, reverse=True)[:reveal]: x[i] = w          # commit the most confident slots
        if verbose: print(step + 1, " ".join(w or "____" for w in x))
        if M not in x: break
    return " ".join(x)

generate(verbose=True)
for steps in (1, 2, 4):
    out = [generate(steps=steps) for _ in range(400)]; print(f"{steps} step(s): {np.mean([o in corpus for o in out]):.0%} valid sentences")
```

**Bài học trong con số:** điền hết trong 1 bước thì các ô không biết nhau chọn gì, ra câu lộn xộn ("tôi uống cơm nóng"). Nhiều bước hơn thì khớp hơn. Đây là đánh đổi trung tâm: **song song đổi lấy phụ thuộc**.

## Dòng tiến hóa

| Tên | Đóng góp |
|---|---|
| D3PM (2021) | khuếch tán trên trạng thái rời rạc |
| Diffusion-LM, SSD-LM (2022) | khuếch tán trong không gian embedding |
| SEDD (2023) | học tỉ số xác suất (score entropy) |
| MDLM, MD4 (2024) | mục tiêu che token đơn giản hóa |
| **LLaDA** (2/2025) | 8B từ đầu, ngang LLaMA 3 8B ở nhiều bài |
| Dream (2025) | khởi tạo từ mô hình tự hồi quy |
| Mercury, Gemini Diffusion, Seed Diffusion (2025) | hệ thương mại, trên 1.000 token/giây |
| **Block diffusion** (BD3-LM, 2025) | tự hồi quy theo khối, khuếch tán trong khối; dùng được KV cache |
| Fast-dLLM, SDAR, LLaDA 2.x | tăng tốc; bản 2.1 cho sửa token đã viết |

::more CDLM: diffusion sinh nhanh hơn::

**CDLM** ([2026](https://www.together.ai/blog/consistency-diffusion-language-models)) gỡ hai nút thắt cùng lúc. *Không dùng được KV cache*: đổi mặt nạ attention sang nhân quả **theo khối**, khối đã viết xong thì lưu lại. *Cần nhiều bước*: chưng cất kiểu nhất quán, tức là ở trạng thái còn che nhiều, trò phải đoán giống như khi đã thấy nhiều hơn, nên chốt được nhiều token mỗi bước. Tác giả báo cáo nhanh hơn tới 14,5 lần ở toán và code.

::end::

## Mạnh và yếu

**Mạnh:** song song; điền giữa văn bản tự nhiên; sửa được lỗi (với biến thể cho phép); ràng buộc cả hai phía. **Yếu:** phải định trước độ dài hoặc theo khối; mỗi bước chạy lại cả khối; chất lượng ở model lớn nhất vẫn sau tự hồi quy.

## Chỗ dùng bất ngờ: soạn nháp

**DFlash** (2026) dùng một mô hình khuếch tán khối nhỏ để viết nháp cả khối trong **một** lần chạy, rồi mô hình tự hồi quy lớn kiểm tra ([[speculative]]). Chất lượng do mô hình lớn bảo đảm, tốc độ do khuếch tán. Tác giả báo cáo nhanh hơn 6 lần, và 2,5 lần so với EAGLE-3.

```quiz
Q: Khuếch tán che token giống và khác BERT thế nào?
A: Giống: đoán token bị che, không có causal mask. Khác: tỉ lệ che thay đổi từ 0 tới 100% và loss có trọng số để thành mô hình sinh.
Q: Vì sao sinh trong 1 bước cho câu lộn xộn?
A: Các vị trí được lấy mẫu độc lập, không biết nhau chọn từ gì.
Q: Block diffusion giải quyết vấn đề gì?
A: Cho sinh dài tùy ý và dùng lại KV cache, bằng cách đi tự hồi quy giữa các khối.
Q: Vì sao mô hình khuếch tán hợp làm bản nháp cho speculative decoding?
A: Nó sinh cả khối trong một lần chạy; lỗi không sao vì mô hình lớn sẽ kiểm tra.
```
