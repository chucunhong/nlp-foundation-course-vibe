---
id: du-lieu
title: Bản đồ dữ liệu huấn luyện: từ Common Crawl đến môi trường RL
part: 5
level: 2
minutes: 40
prereq: pretrain tien-xu-ly
---
Hai model cùng kiến trúc, cùng cỡ, khác dữ liệu thì khác hẳn nhau. [[pretrain]] nói về các **bước** làm dữ liệu; bài này nói về các **bộ dữ liệu** có tên, và ba quyết định đứng sau chúng: lọc gì, khử trùng thế nào, trộn bao nhiêu.

## Các bộ pretrain qua các đời

| Bộ | Năm | Cỡ | Điều mới |
|---|---|---|---|
| BooksCorpus, WebText | 2015, 2019 | 7 nghìn sách; 40 GB | trang được Reddit dẫn ≥ 3 điểm = đã có người chọn hộ |
| **CCNet** | 2019 | nhiều ngôn ngữ | giữ trang *giống Wikipedia* theo mô hình n-gram |
| **C4** (T5) | 2019 | ~156 tỷ token | luật tay: câu có dấu kết, bỏ trang có từ cấm |
| **The Pile** | 2020 | 825 GiB | ghép 22 nguồn chọn lọc, mở |
| **RefinedWeb** (Falcon) | 2023 | mở 600 tỷ token | *chỉ web* cũng đủ tốt nếu lọc kỹ |
| RedPajama v1, v2 | 2023 | v2: hơn 100 nghìn tỷ token thô | chép lại công thức LLaMA; v2 kèm sẵn **tín hiệu chất lượng** để tự lọc |
| **Dolma** (OLMo) | 2024 | 3 nghìn tỷ token | mở cả dữ liệu lẫn mã xử lý |
| **FineWeb**, FineWeb-Edu | 2024 | 15 và 1,3 nghìn tỷ | thử từng luật bằng model nhỏ; Edu lọc theo tính giáo dục |
| **DCLM** | 2024 | kho 240 nghìn tỷ | biến việc chọn dữ liệu thành **cuộc thi**: cố định model, thay dữ liệu |
| Nemotron-CC | 2024 | 6,3 nghìn tỷ | lọc nhẹ tay hơn, viết lại trang kém |
| The Stack v1, v2 | 2022, 2024 | v1: 3,1 TB, 30 ngôn ngữ lập trình; v2: 619 | mã nguồn, chú ý giấy phép |
| **Common Pile** | 2025 | 8 TB | chỉ dữ liệu công cộng hoặc giấy phép mở |
| CulturaX, FineWeb2 | 2023, 2025 | 167; hơn 1.000 ngôn ngữ | đa ngữ, có tiếng Việt ([[da-ngu]]) |

**Common Crawl** đứng sau hầu hết bảng này: một tổ chức phi lợi nhuận thu thập hàng tỷ trang mỗi đợt từ 2007. Các bộ chỉ khác nhau ở cách **lọc cùng một kho**.

## Lọc bằng luật hay bằng model?

- **Luật** (C4, Gopher, RefinedWeb, FineWeb, Dolma): dễ giải thích, giữ đa dạng, bỏ sót nhiều trang dở.
- **Model** (GPT-3, LLaMA, DCLM): huấn luyện bộ phân loại "giống dữ liệu tốt hay giống web bất kỳ". Điểm benchmark tăng rõ, nhưng "tốt" nghĩa là **giống mẫu bạn đưa**.

```python
import numpy as np
rng = np.random.default_rng(0)
vocab = ["theorem", "proof", "river", "history", "recipe", "salt", "lol", "gonna", "click", "buy", "the", "of"]
genre = {"textbook": [6, 6, 2, 4, 0, 0, 0, 0, 0, 0, 9, 9], "news": [0, 0, 4, 6, 1, 0, 0, 1, 1, 1, 9, 8], "cooking": [0, 0, 1, 0, 8, 7, 1, 1, 1, 1, 9, 5], "chat": [0, 0, 1, 0, 1, 1, 8, 7, 1, 1, 7, 2], "spam": [0, 0, 0, 0, 1, 0, 1, 1, 9, 9, 5, 1]}
share = {"textbook": .05, "news": .25, "cooking": .15, "chat": .30, "spam": .25}
G = {g: (np.array(w) + .3) / (np.array(w) + .3).sum() for g, w in genre.items()}
pool = [(g, rng.multinomial(40, G[g])) for g in rng.choice(list(share), 5000, p=list(share.values()))]
good, web = G["textbook"], sum(share[g] * G[g] for g in G)
score = np.array([x @ np.log(good / web) for _, x in pool]); names = np.array([g for g, _ in pool])
print("keep    " + "".join(f"{g:>10s}" for g in share))
for keep in (1, .5, .25, .1):
    k = names[np.argsort(-score)[:int(keep * len(pool))]]; print(f"{keep:4.0%}    " + "".join(f"{(k == g).mean():10.0%}" for g in share))
```

Thư rác biến mất ngay, nhưng giọng nói chuyện đời thường cũng biến mất theo. Lọc mạnh như FineWeb-Edu hay DCLM bỏ khoảng 90% dữ liệu; Nemotron-CC lập luận rằng làm vậy thì **không còn đủ chữ** cho lần huấn luyện 15 nghìn tỷ token.

## Khử trùng ở cỡ hàng tỷ: LSH

MinHash cho chữ ký $n$ số mỗi tài liệu ([[tien-xu-ly]]), nhưng so từng cặp vẫn quá nhiều. **LSH** chia chữ ký thành $b$ dải, mỗi dải $r$ số; hai tài liệu chỉ được so khi **trùng cả một dải**. Với độ giống Jaccard $s$:

$$P(\text{được so})=1-(1-s^r)^b,\qquad \text{điểm gãy } s^*\approx(1/b)^{1/r}$$

::math::
**Nghĩa.** $s$ là độ giống của hai tài liệu, cũng là xác suất một số trong chữ ký trùng nhau. Mỗi dải có $r$ số, có $b$ dải. Chỉ cần **một** dải trùng hoàn toàn là cặp đó được đem so.

**Vì sao.** Một dải trùng cả: $s^r$. Không dải nào trùng: $(1-s^r)^b$. Lấy 1 trừ đi. Mũ $r$ loại cặp ít giống, mũ $b$ cho cặp rất giống nhiều cơ hội: kết quả là một bậc thang dốc.

**Ví dụ.** $b=20,r=5$. Giống 80%: $1-(1-0{,}328)^{20}=99{,}96\%$ được so. Giống 30%: chỉ 4,7%. Điểm gãy ở khoảng $(1/20)^{1/5}=0{,}55$.
::endmath::

```python
def candidate(s, b, r): return 1 - (1 - s**r)**b
print("similarity     0.50   0.70   0.80   0.90   0.95   0.99   threshold")
for b, r in ((20, 5), (50, 10), (9, 13), (20, 450)): print(f"b={b:3d} r={r:3d}  " + " ".join(f"{candidate(s, b, r):6.3f}" for s in (.5, .7, .8, .9, .95, .99)) + f"   {(1 / b)**(1 / r):.3f}")
```

Cấu hình $b=20,r=450$ (Lee và cộng sự 2021) chỉ bắt các cặp giống nhau trên 99%. Bài đó tìm thấy một câu 61 từ lặp hơn **60.000 lần** trong C4. Khử trùng làm model bớt chép nguyên văn, và bớt trùng giữa tập huấn luyện và tập kiểm tra.

::play lsh::

## Trộn: nguồn nhỏ được lặp mấy vòng?

Lấy mẫu theo cỡ thì web nuốt hết; lấy đều thì nguồn nhỏ bị đọc lại hàng chục vòng và model học vẹt. Hai cách dung hòa: mũ $p\propto n^\alpha$ với $0<\alpha<1$, hoặc **UniMax**: chia đều, nhưng **chặn số vòng** của mỗi nguồn.

```python
size = {"web": 5000, "code": 400, "papers": 150, "math": 30, "Vietnamese": 8}; budget = 2000        # billions of tokens, invented
def by_power(a): z = sum(n**a for n in size.values()); return {k: budget * n**a / z for k, n in size.items()}
def unimax(cap):
    left, out, items = budget, {}, sorted(size.items(), key=lambda t: t[1])
    for i, (k, n) in enumerate(items): out[k] = min(left / (len(items) - i), cap * n); left -= out[k]
    return out
for name, mix in (("by size", by_power(1)), ("alpha 0.5", by_power(.5)), ("uniform", by_power(0)), ("UniMax, 4 epochs", unimax(4))):
    print(f"{name:17s}" + "  ".join(f"{k} {mix[k] / budget:4.0%} x{mix[k] / size[k]:.1f}" for k in size))
```

Số sau `x` là số vòng. "Đều" bắt model đọc phần tiếng Việt 50 vòng. Muốn tối ưu thật sự: huấn luyện nhiều model **tí hon** với tỉ lệ khác nhau rồi khớp một hàm dự đoán (**RegMix**: 512 model 1 triệu tham số), hoặc DoReMi. Chỗ yếu chung: tỉ lệ tốt cho model nhỏ chưa chắc tốt cho model lớn.

::more Ngoài tiếng Anh thì nên lọc gắt hay giữ nhiều?::

[Aynetdinov 2026](https://arxiv.org/abs/2604.28075) thử với tiếng Đức trên 500 triệu trang web: lọc gắt lấy phần tốt nhất rồi **lặp nhiều vòng** thắng việc đọc một lượt kho lớn lọc nhẹ, và vẫn thắng sau 7 vòng. Đây là gợi ý đáng thử cho tiếng Việt, nhưng mới được kiểm chứng ở tiếng Đức.

::end::

## Dữ liệu sau pretrain

| Loại | Bộ tiêu biểu | Ghi chú |
|---|---|---|
| Tác vụ viết thành chỉ dẫn | **FLAN** (2021, hơn 60 tác vụ), T0 | mở đầu instruction tuning |
| Model tự sinh | Self-Instruct, Alpaca (52 nghìn), OpenHermes | rẻ; thừa hưởng lỗi và điều khoản của model thầy |
| Người viết | **OpenAssistant** (161.443 tin nhắn, 35 thứ tiếng), Dolly | đắt, chất lượng không đều |
| Hội thoại thật | ShareGPT, **WildChat**, LMSYS-Chat-1M (mỗi bộ sau 1 triệu) | đúng nhu cầu người dùng; lo riêng tư |
| Ít mà tốt | LIMA (1.000 ví dụ) | [[can-chinh]] |
| Sở thích | HH-RLHF; **UltraFeedback** (GPT-4 chấm); HelpSteer2 (10 nghìn cặp) | cho reward model, DPO |
| Suy luận | OpenThoughts3 (1,2 triệu, thầy QwQ-32B) | thầy điểm cao hơn chưa chắc dạy tốt hơn |
| Công thức trọn gói | **Tülu 3**, Olmo 3 | mở dữ liệu, mã, công thức |
| **Môi trường RL** | SWE-smith (50 nghìn việc, 128 kho mã), SWE-rebench (hơn 21 nghìn) | mẫu không còn là *chữ* mà là **việc + bộ kiểm tra** ([[rl-agent]]) |

Hàng cuối là thay đổi lớn nhất gần đây. Dựng môi trường chạy được rất tốn, nên SWE-ZERO (2026) dùng 300 nghìn vết làm việc **không cần chạy** để dạy nền, rồi chỉ 13 nghìn vết có chạy thật để rèn.

## Ba rủi ro của dữ liệu web

- **Nguồn đang đóng lại.** Khảo sát 14.000 tên miền: chỉ trong một năm 2023–2024, hơn 28% token thuộc nhóm nguồn quan trọng nhất của C4 đã cấm thu thập hoàn toàn.
- **Đầu độc.** Carlini và cộng sự (2023) cho thấy có thể đã đầu độc 0,01% của LAION-400M với **60 đô la**, bằng cách mua lại tên miền hết hạn mà bộ dữ liệu còn trỏ tới. Chữa: lưu mã băm của nội dung.
- **Chữ do model viết** lẫn vào web sau 2022: khó lọc, dễ làm nghèo đa dạng.

```quiz
Q: Các bộ C4, FineWeb, DCLM khác nhau chủ yếu ở đâu?
A: Ở cách lọc và khử trùng; phần lớn đều lấy từ cùng kho Common Crawl.
Q: Lọc bằng bộ phân loại có rủi ro gì?
A: "Tốt" thành "giống mẫu đã chọn": mất giọng văn khác, và có thể bỏ khoảng 90% dữ liệu nên thiếu chữ cho lần huấn luyện dài.
Q: Trong LSH, tăng r làm gì, tăng b làm gì?
A: Tăng r đòi giống hơn mới được so (điểm gãy lên cao); tăng b cho thêm cơ hội trùng (điểm gãy xuống thấp).
Q: UniMax tránh lỗi nào của cách chia đều?
A: Nguồn nhỏ bị lặp quá nhiều vòng; UniMax chặn số vòng và dồn phần dư cho nguồn lớn hơn.
Q: Dữ liệu RL cho agent khác dữ liệu SFT ở điểm nào?
A: Mỗi mẫu là một việc kèm môi trường và bộ kiểm tra, không phải một câu trả lời mẫu.
```
