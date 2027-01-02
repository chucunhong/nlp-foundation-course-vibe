---
id: benchmark
title: Benchmark: bản đồ, nhiễm dữ liệu và cách đọc bảng điểm
part: 8
level: 2
minutes: 35
prereq: do-do-sinh
---
Benchmark là thước đo chung của ngành. Nó có vòng đời: ra mắt, bị tối ưu, bão hòa, bị thay. Hiểu vòng đời đó quan trọng hơn thuộc tên.

## Dòng thời gian

| Thời kỳ | Tiêu biểu | Đo gì |
|---|---|---|
| 1990–2010 | Penn Treebank, CoNLL-2003, WMT, TREC | từng tác vụ |
| 2015–2019 | SNLI, **SQuAD**, ARC, **GLUE**, SuperGLUE, WinoGrande | đọc hiểu, suy luận câu |
| 2019–2022 | HellaSwag, **MMLU**, MATH, BIG-bench, **GSM8K**, HumanEval, TruthfulQA | kiến thức, suy luận |
| 2023–2024 | MT-Bench, **Chatbot Arena**, IFEval, **GPQA**, **SWE-bench**, MMMU, LongBench | trợ lý, chuyên gia, kỹ thuật |
| 2024–nay | AIME hằng năm, **HLE**, FrontierMath, **ARC-AGI-2**, LiveBench, SWE-bench Pro, Terminal-Bench, τ-bench, BrowseComp, OSWorld, GDPval | agent, việc thật, chống nhiễm |

## Theo năng lực

- **Kiến thức**: MMLU-Pro, SimpleQA. **Toán**: MATH, AIME, FrontierMath. **Khoa học**: GPQA, HLE.
- **Code**: LiveCodeBench, SWE-bench. **Agent**: xem [[agent]].
- **Làm theo chỉ dẫn**: IFEval, FollowBench. **Ngữ cảnh dài**: needle, RULER, LongBench, NoCha.
- **Đa ngữ**: FLORES, Global-MMLU, MMLU-ProX; tiếng Việt: VMLU, ViLLM-Eval, VLSP.
- **An toàn**: HarmBench, AdvBench, BBQ, AgentHarm.
- **Đa phương thức**: MMMU, MathVista, DocVQA, ChartQA, Video-MME.

## Từ điển bảng điểm

Những tên hay gặp trong bài báo. Cột cuối là mốc để đọc con số cho đúng.

| Tên | Hỏi gì | Cỡ, dạng | Mốc |
|---|---|---|---|
| LAMBADA (2016) | đoán từ cuối, cần cả đoạn văn | điền từ | lúc ra mắt: model dưới 1% |
| RACE (2017) | đọc hiểu đề thi tiếng Anh Trung Quốc | gần 100.000 câu, 4 lựa chọn | trần của người 95% |
| **TriviaQA** (2017) | đố vui kiến thức | 95 nghìn cặp hỏi–đáp | chạy không tài liệu = đo trí nhớ |
| Natural Questions (2019) | câu hỏi thật gõ vào Google | đáp án từ Wikipedia | đáp án cũ dần theo năm |
| ARC-Easy / Challenge (2018) | khoa học phổ thông | 7.787 câu, thường 4 lựa chọn | Challenge = câu mà tra cứu đơn giản làm sai |
| OpenBookQA (2018) | khoa học + suy luận thường thức | khoảng 6.000 câu | người gần 92% |
| CommonsenseQA (2018) | thường thức | 12.247 câu, 5 lựa chọn | người 89% |
| HotpotQA (2018) | ghép nhiều tài liệu | 113 nghìn câu | nhiều câu vẫn giải được từ một tài liệu |
| **HellaSwag** (2019) | chọn câu tiếp hợp lý | 4 lựa chọn | người trên 95%; nay đã bão hòa |
| PIQA (2019) | thường thức vật lý | 2 lựa chọn | người 95%, may rủi 50% |
| SocialIQA (2019) | tình huống xã hội | 38.000 câu, 3 lựa chọn | may rủi 33% |
| BoolQ (2019) | có / không | 2 lựa chọn | người 90%; luôn trả lời "có" đã 62% |
| DROP (2019) | đọc rồi cộng, đếm, so sánh | 96 nghìn câu, F1 | người 96% |
| WinoGrande (2019) | đại từ chỉ ai | 2 lựa chọn | lọc bớt câu đoán được nhờ thống kê |
| **MMLU** (2020) | 57 môn | 4 lựa chọn | may rủi 25%; một phần đáp án sai |
| MMLU-Pro (2024) | như trên, khó hơn | tới 10 lựa chọn | thấp hơn MMLU 16–33 điểm |
| MedQA (2020) | thi hành nghề y | 12.723 câu tiếng Anh | |
| StrategyQA (2021) | có / không, cần nhiều bước ngầm | 2.780 câu | may rủi 50% |
| TruthfulQA (2021) | câu hay bị hiểu lầm | 817 câu | model lớn hơn từng tệ hơn |
| **GSM8K** (2021) | toán đố tiểu học | 8,5 nghìn bài | nay gần 100% |
| **MATH** (2021) | toán thi học sinh giỏi | 12.500 bài; hay dùng bản 500 câu | hỏi rõ là bản nào |
| BIG-bench, **BBH** (2022) | 204 tác vụ; BBH là 23 tác vụ khó | nhiều dạng | |
| AGIEval, C-Eval, CMMLU (2023) | đề thi thật; hai bộ sau tiếng Trung | trắc nghiệm | |
| **HaluEval** (2023) | phát hiện câu bịa | ChatGPT sinh + người gắn nhãn | đo *phát hiện*, không đo *tỉ lệ bịa* |
| IFEval (2023) | làm đúng yêu cầu kiểm được bằng máy | khoảng 500 prompt, 25 loại | không đo chất lượng nội dung |
| **GPQA** Diamond (2023) | khoa học trình độ tiến sĩ | bộ chính 448 câu; Diamond 198 | tính cả bộ: chuyên gia 65%, người ngoài ngành 34% |
| MathVista, MMMU (2023) | toán trên ảnh; 30 môn có hình | 6.141; 11,5 nghìn câu | thử bỏ ảnh xem điểm còn bao nhiêu |
| OlympiadBench (2024) | toán, lý olympic | 8.476 bài | |

Điểm ở các bộ khác số lựa chọn **không so thẳng được**. Trừ phần may rủi: $\text{điểm hiệu chỉnh}=\frac{\text{đúng}-c}{1-c}$ với $c$ là xác suất đoán bừa trúng.

::math::
**Nghĩa.** "Đúng" là tỉ lệ trả lời đúng, $c$ là phần trúng nhờ đoán bừa. Kết quả là tỉ lệ câu model **thật sự biết**: 0 là chỉ đoán, 1 là biết hết.

**Vì sao.** Giả sử model biết phần $k$ và đoán bừa phần còn lại: đúng $=k+(1-k)c$. Giải ra $k$ thì được công thức này. Nó coi mọi đoán đều là bừa, nên chỉ là ước lượng.

**Ví dụ.** Đúng 80%. Bốn lựa chọn, $c=0{,}25$: $0{,}55/0{,}75=73\%$. Hai lựa chọn, $c=0{,}5$: $0{,}3/0{,}5=60\%$. Đúng 25% với bốn lựa chọn: 0%.
::endmath::

```python
import math
rows = [("BoolQ, majority baseline", .62, .62, 3270), ("PIQA", .80, 1 / 2, 1838), ("MMLU", .80, 1 / 4, 14042), ("MMLU-Pro", .80, 1 / 10, 12032), ("GPQA Diamond", .80, 1 / 4, 198)]
print("test set                     raw  corrected   95% margin of the raw score")
for name, acc, chance, n in rows: print(f"{name:26s} {acc:5.0%} {(acc - chance) / (1 - chance):9.0%}     ± {1.96 * math.sqrt(acc * (1 - acc) / n):.1%}")
```

Cùng 80% nhưng PIQA chỉ còn 60% là thật sự biết. Và GPQA Diamond có 198 câu: hai model hơn kém nhau 3 điểm là **chưa phân biệt được**.

## Cách chấm trắc nghiệm

Hai cách cho điểm khác nhau trên cùng model: so **log-xác suất** của từng lựa chọn, hoặc để model **viết** rồi trích đáp án. Số ví dụ mẫu, định dạng, thứ tự lựa chọn đều làm lệch vài điểm. Dùng cùng một bộ công cụ (lm-evaluation-harness, HELM, lighteval, Inspect).

## Nhiễm dữ liệu

Đề thi lọt vào dữ liệu huấn luyện. Dấu hiệu: điểm cao với đề cũ, tụt với đề mới cùng độ khó; model viết tiếp được nguyên văn đề. Phát hiện: trùng n-gram dài, so độ khó đề trước/sau ngày cắt dữ liệu, viết lại đề. Chống: đề kín, đề mới liên tục (LiveBench), đề sinh theo mẫu (GSM-Symbolic).

```python
import numpy as np
rng = np.random.default_rng(0); n = 1000; skill = .55; leaked = rng.random(n) < .3                       # 30% of an old test leaked into training
old = np.where(leaked, rng.random(n) < .98, rng.random(n) < skill); new = rng.random(n) < skill           # memorized items vs fresh items of equal difficulty
print(f"old test {old.mean():.2f}, fresh test {new.mean():.2f}: the {old.mean() - new.mean():.2f} gap is memory, not skill")
grams = lambda t, k=8: {tuple(t[i:i+k]) for i in range(len(t) - k + 1)}
q = "if a train leaves at noon and travels sixty miles per hour how far has it gone by three".split()
corpus = ("forum post : " + " ".join(q) + " answer 180").split(); clean = "a train ride at noon is sixty miles of quiet fields and three stops".split()
for name, c in (("leaked page", corpus), ("clean page", clean)): print(f"{name}: {len(grams(q) & grams(c)) / len(grams(q)):.0%} of 8-grams found")
```

::play lucky::

## Bảng xếp hạng nói dối thế nào

- **Chọn điểm đẹp**: 64 lần thử lấy tốt nhất, so với đối thủ một lần. Đọc chú thích.
- **Trung bình các thang khác nhau**: thứ hạng đổi theo cách gộp.
- **Harness lạ**: điểm agent đo cả khung chạy lẫn model.
- **Arena**: đo sở thích, chịu ảnh hưởng của văn phong; thử riêng nhiều biến thể rồi chỉ công bố cái tốt nhất làm lệch.
- **Goodhart**: khi thước đo thành mục tiêu, nó không còn là thước đo tốt.

```python
true = .70; scores = rng.binomial(500, true, (10000, 20)) / 500                       # 20 identical variants on a 500-question test
print(f"every variant is truly {true:.2f}; the best of 20 reports {scores.max(1).mean():.3f}")
```

::more Nghịch lý Simpson: thắng ở mọi nhóm mà vẫn thua chung cuộc::

| | Câu dễ | Câu khó | Tổng |
|---|---|---|---|
| Model A | 95/100 = **95%** | 160/400 = **40%** | 255/500 = 51% |
| Model B | 360/400 = 90% | 30/100 = 30% | 390/500 = **78%** |

A giỏi hơn ở **cả hai** nhóm nhưng tổng lại thua xa, chỉ vì A bị giao toàn câu khó. Độ khó là **biến gây nhiễu**: nó ảnh hưởng cả tới việc ai được giao câu nào lẫn điểm số. Chuyện này xảy ra khi so model bằng nhật ký sản phẩm ([[bandit]]), hoặc khi mỗi model bỏ qua một số câu khác nhau. Cách sửa: cho cả hai làm **cùng bộ câu hỏi**, hoặc so theo từng nhóm rồi gộp với trọng số giống nhau. Ở đây, trọng số đều cho A 67,5% và B 60%.

::end::

::more Ẩn danh có thật ẩn danh?::

Bảng xếp hạng bằng bình chọn dựa vào việc người chấm không biết câu trả lời của model nào. **InterPol** ([Cho & Kim 2026](https://arxiv.org/abs/2603.15220)) train một bộ nhận diện văn phong, phân biệt được cả các model cùng họ. Ai nhận ra được model thì có thể bỏ phiếu hàng loạt để đẩy hạng nó. Vì vậy hãy xem thứ hạng bình chọn là một tín hiệu, đừng dùng làm bằng chứng duy nhất.

::end::

::more Hiểu câu hỏi, hay hiểu người hỏi?::

**XYBench** ([Yerukola 2026](https://arxiv.org/abs/2609.06842), giải Best Resource EMNLP) gồm 8.115 câu hỏi dựa trên hiểu lầm, như "làm sao đọc XML bằng regex?". Model mạnh trả lời đúng câu chữ 75–92% số lần, nhưng chỉ hướng người hỏi tới giải pháp thật sự cần 33–71%. Lạ ở chỗ khi cho trắc nghiệm, chúng chọn đúng cách trả lời tốt: **nhận ra** và **tự làm** là hai khả năng khác nhau, nên phải đo cả hai.

::end::

## IRT: không phải câu nào cũng đáng như nhau

$$P(\text{đúng})=\sigma\big(a_i(\theta-b_i)\big)$$

::math::
**Nghĩa.** Xác suất làm đúng câu $i$ tùy vào **năng lực trừ độ khó**. $a_i$ cho biết câu đó phân loại giỏi–kém sắc tới đâu.

**Vì sao.** Năng lực bằng độ khó thì $\sigma(0)=50\%$. Câu có $a$ lớn: chỉ cần hơn độ khó một chút là gần như chắc đúng, nên câu đó phân biệt tốt. Câu có $a$ gần 0 thì ai làm cũng như nhau, bỏ đi được.

**Ví dụ.** Model có $\theta=1$. Câu dễ $b=0$, $a=1$: 73%. Câu khó $b=3$: 12%. Câu dễ nhưng sắc, $a=2$, $b=0$: 88%.
::endmath::

$\theta$: năng lực model, $b_i$: độ khó, $a_i$: độ phân biệt. Nhờ đó chọn được 100 câu cho kết quả gần như 14.000 câu (tinyBenchmarks).

> **Kết luận có phụ thuộc cách bày thí nghiệm không?** Một bài được giải á quân ở NeurIPS 2026 chạy lại 1.134 biến thể của các nghiên cứu về thiên vị khi lọc hồ sơ xin việc: đổi **một** lựa chọn thiết kế đã lật ngược kết luận ban đầu tới 26% số lần ở vài bối cảnh. Hãy thử vài cách ra đề hợp lý và báo cáo cả dải kết quả.

::more Nhiều năng lực cùng lúc: IRT đa chiều::

Một câu có thể cần cả an toàn lẫn suy luận, nên thay $a_i\theta$ bằng tích vô hướng $a_i^\top\theta$. [BenchMIRT](https://huggingface.co/blog/allenai/benchmirt) (Ai2, 9/2026) khớp mô hình này trên 100 LLM và hơn 34.000 câu của 16 benchmark. Không được mách trước, nó tìm ra hai trục: an toàn và suy luận chung. Vài điều bất ngờ: BBQ (thiên kiến) đi theo **suy luận** nhiều hơn an toàn; WMDP thì model suy luận giỏi lại điểm *thấp*, vì bộ này tính "biết kiến thức nguy hiểm" là trừ điểm. Giữ 10% số câu là đủ xếp hạng gần như cũ. Bài học: tên của benchmark không phải là thứ nó đo.

::end::

::more Kiểm tra thích nghi::

Khi đã biết độ khó từng câu, đừng hỏi ngẫu nhiên: câu quá dễ hay quá khó đều gần như không cho thông tin. Lượng thông tin của một câu là $P(1-P)$, lớn nhất khi model có 50% cơ hội đúng. Vậy cứ ước lượng năng lực, chọn câu có độ khó gần nhất, hỏi, rồi ước lượng lại. [HELM](https://crfm.stanford.edu/2025/06/04/reliable-and-efficient-evaluation.html) (Stanford) đã công bố độ khó tính sẵn cho 22 bộ dữ liệu.

::play cat::

```python
import numpy as np
rng = np.random.default_rng(0); bank = rng.normal(0, 1.5, 1000); P = lambda t, b: 1 / (1 + np.exp(-(t - b))); grid = np.linspace(-4, 4, 161)   # 1,000 questions with known difficulty
def test(theta, n, adaptive, g):
    logp = -grid ** 2 / 2; left = np.ones(len(bank), bool); est = 0.; path = []
    for i in range(n):
        q = np.where(left, np.abs(bank - est), 9e9).argmin() if adaptive else g.choice(np.flatnonzero(left))    # most informative question: a 50-50 one at the current estimate
        ok = g.random() < P(theta, bank[q]); left[q] = False; logp += np.log(P(grid, bank[q]) if ok else 1 - P(grid, bank[q]))
        w = np.exp(logp - logp.max()); est = (w * grid).sum() / w.sum(); path.append(est)
    return np.array(path)
models = rng.normal(0, 1.2, 200); err = {a: np.sqrt(np.mean([(test(t, 100, a, np.random.default_rng(i)) - t) ** 2 for i, t in enumerate(models)], 0)) for a in (False, True)}
print("questions   random   adaptive   (typical error of the ability estimate)")
for n in (10, 25, 50, 100): print(f"{n:9d}   {err[False][n - 1]:6.2f}   {err[True][n - 1]:8.2f}")
```

Lợi ích rõ dần sau vài chục câu: cùng sai số thì cần ít câu hơn. Hai cảnh báo: độ khó phải được đo trước trên nhiều model, và nếu bộ câu đã lọt vào dữ liệu huấn luyện thì thích nghi cũng không cứu được.

::end::

::more Bao nhiêu người chấm cho mỗi câu?::

Có tiền cho 3000 lượt chấm: 3000 câu × 1 người, hay 300 câu × 10 người? [Forest vs Tree](https://research.google/blog/building-better-ai-benchmarks-how-many-raters-are-enough/) (Google, 2026) mô phỏng trên dữ liệu thật về độ độc hại và an toàn:

- Chỉ cần biết model có khớp **ý kiến đa số** không: thêm **câu** có lợi hơn.
- Cần nắm **phân bố ý kiến** ("7 trên 10 người thấy xúc phạm"): thêm **người**; 3–5 người thường chưa đủ, nên trên 10.

```python
import numpy as np
rng = np.random.default_rng(0); trials = 1500; budget = 1200
def power(K, metric):
    """How often does the better model A (small error) beat model B (larger error) with this split of the budget?"""
    n = budget // K; q = rng.beta(.8, .8, (trials, n)); votes = rng.binomial(K, q) / K                  # q = true share of people who find the item toxic
    a, b = (np.clip(q + rng.normal(0, s, q.shape), 0, 1) for s in (.18, .22))                           # each model's estimate of that share
    if metric == "majority": gold = votes + 1e-6 * rng.normal(size=q.shape) > .5; ea, eb = ((a > .5) != gold), ((b > .5) != gold)
    else: ea, eb = abs(a - votes), abs(b - votes)
    d = eb.astype(float) - ea; return (d.mean(1) / (d.std(1) / n ** .5 + 1e-12) > 1.645).mean()
print("raters per item K:      ", [1, 3, 5, 10, 30])
for m in ("majority", "share"): print(f"power, metric = {m:9s}", [round(float(power(K, m)), 2) for K in (1, 3, 5, 10, 30)])
```

Trong mô phỏng đơn giản này, đo "tỉ lệ ý kiến" tốt nhất ở khoảng 3–5 người chứ không phải trên 10. Con số tối ưu tùy dữ liệu và độ đo; điều chắc chắn là **chiều**: đo phân bố ý kiến cần nhiều người mỗi câu hơn đo đa số.

Bất đồng giữa người gán nhãn phần lớn không phải là nhiễu cần xóa, mà là thông tin. Hãy lưu **từng phiếu**, đừng chỉ lưu nhãn cuối ([[do-do-phan-loai]] nói về đo đồng thuận).

::end::

::more Đo khả năng làm nghiên cứu::

Hai benchmark ra tháng 12/2026 cho thấy cách ra đề mới, khi đề kiểu đố vui đã bão hòa:

| | [FrontierCS 2](https://bair.berkeley.edu/blog/2026/12/03/fcs2/) | [FantasticML](https://bair.berkeley.edu/blog/2026/12/05/fantasticml/) |
|---|---|---|
| Đề | xóa phần đóng góp của một bài báo khỏi repo, bắt agent viết lại | một **câu hỏi nghiên cứu**, dựng lại nhiều phương pháp đang cạnh tranh (trung vị 10) |
| Đạt khi | hơn code của tác giả ở **mọi** độ đo và mọi bài kiểm tra ẩn | hơn phương pháp tốt nhất, và chuyên gia đọc lại |
| Kết quả tự báo cáo | model cao nhất qua 28/48 bài | agent vượt mốc ở gần như mọi bài, nhưng phần lớn là ghép kỹ thuật đã có |

Ba điều nên học khi tự ra đề: (1) giấu bộ chấm và lời giải ở máy khác, agent không với tới; (2) **đòi đạt mọi tiêu chí** thay vì lấy trung bình, vì trung bình che được chỗ tụt; (3) chấm cả harness, vì cùng model nhưng khác harness là một agent khác.

::end::

## Bộ kiểm thử của riêng bạn

Đáng giá hơn mọi bảng xếp hạng. 50–200 ca từ công việc thật, có đáp án rõ, giữ kín, cập nhật khi gặp lỗi mới. Chạy mỗi lần đổi model hoặc prompt.

```quiz
Q: Vì sao cùng model, cùng MMLU mà hai báo cáo ra điểm khác nhau?
A: Khác cách chấm (log-xác suất hay sinh chữ), số ví dụ mẫu, định dạng prompt, cách trích đáp án.
Q: Nêu một cách phát hiện nhiễm dữ liệu.
A: So điểm trên đề ra trước và sau ngày cắt dữ liệu ở cùng độ khó, hoặc tìm n-gram dài trùng với dữ liệu huấn luyện.
Q: Chọn tốt nhất trong 20 biến thể gây ra gì?
A: Điểm báo cáo bị thổi phồng do chọn trúng may mắn, dù mọi biến thể đều như nhau.
Q: Luật Goodhart trong benchmark là gì?
A: Khi điểm số trở thành mục tiêu tối ưu, nó thôi phản ánh năng lực thật.
```
