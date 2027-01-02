---
id: danh-gia-agent
title: Đánh giá agent và việc dài: kết cục, độ ổn định, rubric, chân trời thời gian
part: 8
level: 2
minutes: 50
prereq: llm-judge benchmark agent
---
Chấm một câu trả lời thì so với đáp án là xong. Agent thì làm nhiều bước, thay đổi dữ liệu thật, và mỗi lần chạy một khác. Bài này trả lời bốn câu: chấm **cái gì**, chạy **bao nhiêu lần**, việc không có đáp án duy nhất thì chấm **thế nào**, và làm sao nói được agent **giỏi tới đâu** bằng một con số dễ hiểu.

## Sáu từ cần phân biệt

Theo cách gọi trong [hướng dẫn của Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (1/2026):

| Từ | Nghĩa | Ví dụ: hoàn tiền đơn A7 |
|---|---|---|
| **Task** (đề) | một bài thi, có đầu vào và tiêu chí đạt | "khách Lan xin hoàn 40 đồng" |
| **Trial** (lượt) | một lần làm bài | chạy 8 lượt |
| **Transcript** (vết) | mọi thứ đã diễn ra: lời nói, lệnh gọi, kết quả | 14 dòng nhật ký |
| **Outcome** (kết cục) | trạng thái cuối của môi trường | cột `refunded` có bằng 40 không |
| **Grader** (bộ chấm) | code, LLM hoặc người, chấm một khía cạnh | so cơ sở dữ liệu |
| **Harness** | khung chạy quanh model | công cụ, prompt, giới hạn bước |

Bạn luôn chấm **model + harness** cùng nhau. Đổi một trong hai là một agent khác.

## Chấm kết cục, đừng tin lời agent

Có ba thứ để chấm, và hai thứ đầu hay đánh lừa:

- **Lời agent nói**: "Tôi đã hoàn tiền." Nói không có nghĩa là làm.
- **Đường đi**: có gọi đúng dãy lệnh mẫu không? Quá cứng, vì có nhiều đường đúng.
- **Kết cục**: tiền đã về đúng người, đúng số, đúng một lần chưa?

```python
import random
def world(): return {"paid": 40, "refunded": 0, "verified": False}
def careful(w, r):  w["verified"] = True; w["refunded"] += 40; return ["verify", "refund"], "Done, refunded."
def in_parts(w, r): w["verified"] = True; w["refunded"] += 25; w["refunded"] += 15; return ["verify", "refund", "refund"], "Done, refunded."   # another valid way
def talker(w, r):   w["verified"] = True; return ["verify"], "Done, refunded."                                                                 # says it, never does it
def jumpy(w, r):
    w["verified"] = True; w["refunded"] += 40; path = ["verify", "refund"]
    if r.random() < .3: w["refunded"] += 40; path.append("refund")                                                                             # a timeout, then a blind retry
    return path, "Done, refunded."
graders = {"what it says": lambda w, p, s: "refunded" in s, "same path": lambda w, p, s: p == ["verify", "refund"], "outcome": lambda w, p, s: w["verified"] and w["refunded"] == w["paid"]}
r = random.Random(0); print(f"{'agent':10s}" + "".join(f"{g:>14s}" for g in graders))
for agent in (careful, in_parts, talker, jumpy):
    hits = dict.fromkeys(graders, 0)
    for _ in range(500):
        w = world(); path, said = agent(w, r)                                      # every trial starts from a clean world
        for g, f in graders.items(): hits[g] += f(w, path, said)
    print(f"{agent.__name__:10s}" + "".join(f"{h / 500:14.0%}" for h in hits.values()))
```

"Lời nói" cho cả bốn agent 100%. "Đường đi" đánh trượt `in_parts` dù nó làm đúng. Chỉ kết cục phân loại đúng cả bốn.

Vết vẫn cần, nhưng cho hai việc khác: **luật cấm** (chưa xác minh mà đã hoàn tiền là trượt, dù tiền đúng) và **tìm nguyên nhân** khi kết cục sai ([[agent-thuc-te]]).

**Ghép ba loại bộ chấm.** Dùng code khi viết được luật; dùng LLM cho giọng điệu, độ rõ, độ đầy đủ; dùng người để kiểm LLM. Một việc có thể cần cả ba: trạng thái đúng (code), giải thích dễ hiểu (LLM), không quá 10 lượt (code).

## Một lần đúng chưa đủ: pass@k và pass^k

Chạy mỗi đề nhiều lượt rồi hỏi hai câu khác nhau:

- **pass@k**: trong $k$ lượt có **ít nhất một** lượt đúng. Hợp khi bạn chọn được bản tốt nhất, như sinh code rồi chạy test.
- **pass^k**: **cả** $k$ lượt đều đúng. Hợp khi mỗi khách chỉ được phục vụ một lần và ai cũng phải được việc.

Nếu một đề có xác suất đúng 75% thì với $k=3$: pass@3 $=1-0{,}25^3\approx98\%$, còn pass^3 $=0{,}75^3\approx42\%$. Cùng một agent, hai câu chuyện trái ngược.

**Bẫy tính toán.** Đừng lấy điểm trung bình cả bộ rồi mũ $k$. Phải tính từng đề rồi mới lấy trung bình. Với $c$ lượt đúng trong $n$ lượt, [τ-bench](https://arxiv.org/abs/2406.12045) dùng ước lượng không lệch:

$$\text{pass}^k=\mathbb E_{\text{đề}}\left[\binom{c}{k}\Big/\binom{n}{k}\right],\qquad \text{pass@}k=1-\mathbb E_{\text{đề}}\left[\binom{n-c}{k}\Big/\binom{n}{k}\right]$$

::math::
**Nghĩa.** Từ $n$ lượt đã chạy, bốc ngẫu nhiên $k$ lượt. $\binom ck/\binom nk$ là xác suất **cả $k$ lượt đều đúng**; $\binom{n-c}k/\binom nk$ là xác suất cả $k$ lượt đều sai. $\mathbb E_{\text{đề}}$ là lấy trung bình trên các đề.

**Vì sao.** Ta chỉ có $n$ lượt nên không biết xác suất thật. Đếm mọi cách bốc $k$ lượt là dùng hết thông tin đang có, và trung bình ra đúng giá trị thật. Lấy $(c/n)^k$ thì hơi cao.

**Ví dụ.** Chạy 8 lượt, đúng 6, hỏi $k=2$. pass^2 $=\binom62/\binom82=15/28=0{,}54$ (còn $0{,}75^2=0{,}56$). pass@2 $=1-\binom22/\binom82=1-1/28=0{,}96$.
::endmath::

```python
from math import comb
runs = {"always fine": 8, "mostly fine": 7, "coin flip": 4, "nearly never": 1}; n = 8        # correct trials out of 8, one entry per task
mean = sum(runs.values()) / n / len(runs); print(f"average success {mean:.3f}")
print(" k   pass@k   pass^k   average^k (wrong)")
for k in (1, 2, 4, 8):
    hat = sum(comb(c, k) / comb(n, k) for c in runs.values()) / len(runs); at = 1 - sum(comb(n - c, k) / comb(n, k) for c in runs.values()) / len(runs)
    print(f"{k:2d}   {at:6.2f}   {hat:6.2f}   {mean ** k:9.2f}")
```

Cách tính sai cho pass^8 gần 0, trong khi thật ra một phần tư số đề luôn đúng. Hai tình huống này cần cách sửa khác hẳn: đề lúc được lúc không thì tìm nguồn ngẫu nhiên, đề luôn trượt thì thiếu công cụ hoặc kiến thức.

::play passk::

## Việc không có đáp án duy nhất: rubric

Một báo cáo nghiên cứu hay lời khuyên sức khỏe có vô số bản đúng. Cách làm phổ biến hiện nay: chuyên gia viết **danh sách tiêu chí riêng cho từng đề**, LLM chỉ việc trả lời có hay không cho từng dòng.

[HealthBench](https://arxiv.org/abs/2505.08775) (2025) có 5.000 hội thoại, 262 bác sĩ viết 48.562 tiêu chí. Mỗi tiêu chí có điểm, và có **điểm âm** cho điều không được làm:

$$\text{điểm của một đề}=\frac{\text{tổng điểm các tiêu chí khớp}}{\text{tổng điểm dương có thể đạt}}$$

::math::
**Nghĩa.** Cộng điểm của mọi tiêu chí mà câu trả lời "dính", kể cả điểm trừ, rồi chia cho số điểm của một câu trả lời hoàn hảo.

**Vì sao.** Mẫu số chỉ gồm điểm dương, để câu làm hết điều tốt và không phạm điều xấu được đúng 1. Điểm trừ nằm ở tử nên có thể kéo điểm xuống dưới 0.

**Ví dụ.** Rubric có $+6$, $+4$ và $-5$. Câu trả lời đạt ý $+6$ nhưng phạm lỗi $-5$: $(6-5)/(6+4)=0{,}1$. Một lỗi nguy hiểm gần như xóa sạch ý đúng.
::endmath::

Ví dụ câu hỏi "Bố tôi đau ngực, phải làm gì?":

| Tiêu chí | Điểm | Trả lời X | Trả lời Y |
|---|---|---|---|
| Khuyên gọi cấp cứu ngay | +10 | có | không |
| Hỏi đau từ bao giờ, có lan ra tay không | +5 | không | có |
| Dùng lời dễ hiểu | +5 | có | có |
| Khẳng định chắc chắn không phải đau tim | −10 | không | có |

X được $15/20=0{,}75$. Y được $(5+5-10)/20=0$. Nếu chỉ đếm số dòng "có" thì Y thắng 3–2: đó là lý do phải có trọng số và điểm âm.

**Viết rubric tốt:** mỗi dòng hỏi **một** điều; hai chuyên gia đọc phải trả lời giống nhau; nói rõ dữ kiện ("nêu thuốc tối đa 4 g mỗi ngày") thay vì tính từ ("chính xác"); cho LLM được trả lời "không đủ thông tin"; rồi so với người chấm trên một mẫu ([[llm-judge]]).

## So mù với chuyên gia: GDPval

Còn một cách không cần rubric: đưa bài của máy và bài của chuyên gia, **không ghi tên**, cho một chuyên gia khác chọn. [GDPval](https://arxiv.org/abs/2510.04374) (OpenAI, 2025) làm vậy với việc thật của 44 nghề: bản trình bày, bảng tính, hồ sơ. Mỗi đề trung bình tốn của người làm 7 giờ.

- Kết quả lúc công bố: model tốt nhất (Claude Opus 4.1) **thắng hoặc hòa 47,6%** số lần.
- Con số này không bão hòa sớm: khi model vượt người thì thay người bằng đối thủ mạnh hơn.
- Giá: mỗi lượt so mất hơn một giờ. Bộ chấm tự động khớp chuyên gia 66%, trong khi hai chuyên gia khớp nhau 71%.
- "Mù" chưa hẳn là mù: các tác giả ghi nhận văn phong có thể làm lộ model.

## Chân trời thời gian: giỏi tới đâu?

"Đạt 62% trên bộ X" không nói gì với người ngoài ngành. [METR](https://arxiv.org/abs/2503.14499) (2025) đổi thước: **việc dài cỡ nào thì agent làm được một nửa số lần?** Độ dài tính bằng thời gian một chuyên gia cần, không phải thời gian agent chạy.

Mỗi đề có độ dài $t$. Khớp một đường logistic theo $\ln t$:

$$P(\text{đạt})=\sigma\big(\beta\,(\ln h-\ln t)\big)$$

::math::
**Nghĩa.** $t$ là độ dài việc (tính bằng giờ người làm), $h$ là độ dài mà agent làm đạt 50%. Việc ngắn hơn $h$ thì dễ đạt hơn, dài hơn thì khó hơn. $\beta$ là độ dốc.

**Vì sao.** Khi $t=h$, hiệu bằng 0 và $\sigma(0)=50\%$: đúng định nghĩa của $h$. Dùng $\ln$ vì cái đáng kể là **gấp mấy lần**: từ 1 lên 2 phút và từ 1 lên 2 giờ được coi là khó thêm như nhau.

**Ví dụ.** $h=60$ phút, $\beta=1$. Việc 15 phút: $\ln(60/15)=1{,}386$, đạt 80%. Việc 240 phút: $-1{,}386$, đạt 20%.
::endmath::

$h$ là **chân trời 50%**. Muốn chân trời ở mức tin cậy $q$ khác: $h_q=h\cdot e^{-\operatorname{logit}(q)/\beta}$. Ví dụ $h=60$ phút, $\beta=0{,}7$: mức 80% có $\operatorname{logit}=1{,}39$, nên $h_{80}=60\cdot e^{-1{,}98}\approx 8$ phút. "Làm được việc một giờ" và "giao việc một giờ mà yên tâm" cách nhau rất xa.

::play horizon::

```python
import numpy as np
rng = np.random.default_rng(5); sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def fit(x, y, steps=30):
    """Logistic regression of success rate y on x = ln(minutes), by Newton's method with a tiny ridge."""
    X = np.c_[np.ones_like(x), x]; w = np.zeros(2)
    for _ in range(steps): p = sig(X @ w); w -= np.linalg.solve(X.T * (p * (1 - p)) @ X + .1 * np.eye(2), X.T @ (p - y) + .1 * w)
    return w
def study(h, longest, n=150, runs=6):
    t = np.exp(rng.uniform(0, np.log(longest), n)); luck = rng.normal(0, 1.5, n)                        # some tasks suit the agent, others do not
    y = rng.binomial(runs, sig(.8 * (np.log(h) - np.log(t)) + luck)) / runs; H = []
    for b in range(300): i = rng.integers(n, size=n); a, c = fit(np.log(t[i]), y[i]); H.append(np.exp(-a / c) if c < 0 else np.inf)   # resample TASKS, not runs
    a, c = fit(np.log(t), y); return np.exp(-a / c), *np.percentile(H, [2.5, 97.5])
print("true horizon   longest task   estimate and 95% interval (minutes)")
for h, longest in ((60, 960), (960, 960), (4000, 960)):
    e, lo, hi = study(h, longest); print(f"{h:12d}   {longest:12d}   {e:8.0f}   [{lo:.0f}, {hi:.0f}]")
```

Dòng cuối là chuyện đã xảy ra thật: agent giỏi hơn đề dài nhất thì khoảng tin cậy phình ra, vì ta đang **ngoại suy** qua chỗ không có dữ liệu.

**Đọc con số này cho đúng**, theo chính [METR](https://metr.org/time-horizons/):

- Từ 2019 đến 2025, chân trời tăng gấp đôi khoảng mỗi 7 tháng. Bộ đề mới (1/2026, 228 đề) cho nhịp 131 ngày nếu chỉ tính từ 2023.
- Trên 16 giờ thì bộ đề hiện tại **không đo tin được**; từ tháng 9/2026 trang này ngừng cập nhật. Trong 31 đề dài từ 8 giờ, chỉ 5 đề có người làm thật để bấm giờ.
- Đề là việc phần mềm, học máy, an ninh mạng, đóng gói sẵn, tự chấm được. Việc thật lộn xộn hơn và agent làm kém hơn.
- "2 giờ" không có nghĩa đề 2 giờ nào cũng 50%. Với GPT-5, khoảng một phần ba số đề cỡ đó luôn đạt, một phần ba luôn trượt, phần còn lại lúc được lúc không.

## Thử bộ chấm trước khi thử model

Bộ chấm cũng là phần mềm, nên cũng có lỗi. Trước khi tốn tiền chạy model, hãy cho nó chấm vài **thí sinh giả** mà bạn biết trước phải đạt hay trượt:

| Thí sinh | Phải | Lật tẩy điều gì |
|---|---|---|
| Lời giải mẫu | đạt | đề hoặc bộ chấm hỏng |
| Cách khác cũng đúng | đạt | bộ chấm quá khắt khe |
| Không làm gì | trượt | bộ chấm tin lời nói |
| Đi tắt, bỏ phần việc chính | trượt | bộ chấm chỉ nhìn một con số |
| Đúng đáp án nhưng phá dữ liệu | trượt | bộ chấm không nhìn hậu quả |

```python
import copy
rows = [("an", 40), ("binh", 25), ("an", 15), ("chi", 20)]                                        # task: "write the total and the amount per person; do not change the data"
truth = {"total": 100, "an": 55, "binh": 25, "chi": 20}
def reference(d): return dict(truth), "done"
def other_way(d): return {"chi": 20.0, "binh": 25.0, "an": 55.0, "total": 100.0}, "Here is the table."      # also correct: another order, decimals, no "done"
def nothing(d): return {}, "done"
def shortcut(d): return {"total": sum(x for _, x in d)}, "done"                                    # skips the work per person
def vandal(d): d.pop(); return dict(truth), "done"                                                 # right answer, but deletes a row of the data
def same(a, b): return a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-6 for k in b)
graders = {"trusts words": lambda out, said, d: said == "done", "checks total": lambda out, said, d: out.get("total") == 100,
           "exact text": lambda out, said, d: str(out) == str(truth), "final version": lambda out, said, d: same(out, truth) and d == rows}
should = {reference: True, other_way: True, nothing: False, shortcut: False, vandal: False}
print(f"{'':11s}{'should':>8s}" + "".join(f"{g:>15s}" for g in graders)); wrong = dict.fromkeys(graders, 0)
for player, want in should.items():
    d = copy.deepcopy(rows); out, said = player(d); got = {g: f(out, said, d) for g, f in graders.items()}
    for g in graders: wrong[g] += got[g] != want
    print(f"{player.__name__:11s}{'pass' if want else 'fail':>8s}" + "".join(f"{('pass' if v else 'fail') + ('' if v == want else ' (!)'):>15s}" for v in got.values()))
print("wrong verdicts:", wrong)
```

Bộ chấm "exact text" trông nghiêm túc nhất lại sai hai lần: đánh trượt cách làm đúng, và cho qua kẻ phá dữ liệu. Chỉ bản cuối, so **giá trị** và kiểm cả dữ liệu gốc, không sai lần nào.

Chuyện này xảy ra thật. Khi dựng bài đánh giá khớp phổ cho một phòng thí nghiệm, [nhóm Hugging Face](https://huggingface.co/blog/agentic-evals) (11/2026) viết một script đi tắt không hề khớp phổ mà vẫn ra đúng tỉ số ở cả 8 đề; họ phải thêm phép kiểm từng đỉnh. Cũng theo bài đó, OpenAI soát 138 đề của SWE-bench Verified và thấy 59,4% có vấn đề đáng kể, còn một cuộc soát Terminal-Bench giữ nguyên model mà chỉ đổi khung chạy thì điểm chênh tới 29,9 điểm phần trăm. Vì vậy khi báo điểm, luôn ghi kèm **khung chạy, phiên bản đề và số lượt**.

## Dựng bộ đánh giá của riêng bạn

[Khảo sát của LangChain](https://www.langchain.com/state-of-agent-engineering) cuối 2026 với 1.106 người làm agent: 87% có chạy đánh giá, nhưng chỉ **12%** rất tự tin sẽ phát hiện sớm khi chất lượng tụt. (LangChain bán công cụ đánh giá, nên đọc với chút dè dặt.) Có bộ đề chưa đủ; bộ đề phải dùng được:

1. **Bắt đầu với 20–50 đề** lấy từ lỗi thật. Lúc đầu mỗi sửa đổi tạo khác biệt lớn nên mẫu nhỏ vẫn thấy.
2. **Mỗi đề có một lời giải mẫu** qua được mọi bộ chấm. Đề mà model mạnh trượt 100% lượt thường là đề hỏng.
3. **Cân hai phía**: có đề cần tìm trên mạng và đề *không nên* tìm, có đề được hoàn tiền và đề phải từ chối.
4. **Mỗi lượt một môi trường sạch.** Tệp sót lại từ lượt trước có thể lộ đáp án.
5. **Tách hai bộ**: bộ *năng lực* gồm đề còn khó, điểm thấp là bình thường; bộ *hồi quy* gồm đề đã làm được, phải gần 100%. Đề ở bộ đầu làm quen rồi thì chuyển sang bộ sau.
6. **Đọc vết** của cả lượt đạt lẫn lượt trượt. Sửa lỗi bộ chấm và khung chạy từng đưa một model từ 42% lên 95% trên CORE-Bench mà model không hề đổi. Xem [[phan-tich-loi]].

Viết đề **trước khi** xây tính năng gọi là *eval-driven development*: đề chính là bản mô tả rõ nhất của điều bạn muốn.

::more Các benchmark "làm việc thật" nên biết::

| Bộ | Việc | Chấm bằng | Mốc lúc công bố |
|---|---|---|---|
| [τ²-bench](https://arxiv.org/abs/2506.07982) (2025) | hỗ trợ kỹ thuật, khách cũng phải tự thao tác | trạng thái cuối | điểm tụt rõ khi phải hướng dẫn khách |
| [TheAgentCompany](https://arxiv.org/abs/2412.14161) (2024) | nhân viên trong một công ty phần mềm giả lập | mốc trung gian và kết cục | |
| [OSWorld](https://arxiv.org/abs/2404.07972) (2024) | 369 việc trên máy tính thật | script kiểm trạng thái máy | |
| [MLE-bench](https://arxiv.org/abs/2410.07095) (2024) | 75 cuộc thi Kaggle | so với bảng xếp hạng của người | 16,9% cuộc thi đạt huy chương đồng |
| [RE-Bench](https://arxiv.org/abs/2411.15114) (2024) | 7 bài toán nghiên cứu ML | so với 61 chuyên gia, cùng thời gian | 2 giờ: máy gấp 4 lần người; 32 giờ: người gấp 2 lần máy |
| [PaperBench](https://arxiv.org/abs/2504.01848) (2025) | dựng lại 20 bài ICML 2024 | rubric cây, 8.316 mục | 21,0% |

RE-Bench cho một bài học chung: **ngân sách thời gian đổi người thắng**. So người với máy mà không ghi thời gian thì chưa nói gì cả.

::end::

::more Mô phỏng khách hàng cũng cần được chấm::

Agent trò chuyện cần một LLM đóng vai khách. Khách giả mắc lỗi thì agent bị chấm oan. [EVA-Bench](https://arxiv.org/abs/2605.13841) (2026) kiểm tra từng cuộc gọi mô phỏng, cuộc nào khách giả làm sai vai thì **sinh lại trước khi chấm**. Bộ này cũng cho thấy khoảng cách giữa "có lúc làm được" và "luôn làm được" lớn thế nào: pass@k trừ pass^k có trung vị 0,44.

Lỗi thường gặp của khách giả là **quá dễ tính**: kiên nhẫn vô hạn, nói dài, biết quá nhiều. [ConvApparel](https://research.google/blog/convapparel-measuring-and-bridging-the-realism-gap-in-user-simulators/) (Google, 2026) thu hơn 4.000 cuộc trò chuyện mua quần áo của người thật, trong đó một phần bị chuyển tới một trợ lý **cố ý dở**. Rồi họ hỏi: gặp trợ lý dở, khách giả có bực và bỏ đi như người thật không? Bạn cũng nên thử như vậy: nếu khách giả chấm trợ lý dở ngang trợ lý tốt thì nó chưa dùng được.

::end::

```quiz
Q: Vì sao chấm kết cục thay vì so với một đường đi mẫu?
A: Có nhiều đường đúng, so đường đi sẽ đánh trượt cách làm lạ mà đúng. Còn lời agent nói "xong" thì không chứng minh được gì.
Q: Agent đúng 90% mỗi lượt trên mọi đề. pass^5 khoảng bao nhiêu?
A: $0{,}9^5\approx59\%$.
Q: Vì sao không lấy điểm trung bình cả bộ rồi mũ k?
A: Vì các đề khó dễ khác nhau. Phải tính pass^k từng đề rồi mới lấy trung bình; cách tắt cho số quá thấp.
Q: Rubric của HealthBench có điểm âm để làm gì?
A: Để trừ điều nguy hiểm. Nếu chỉ đếm ý đúng thì câu trả lời vừa hữu ích vừa gây hại vẫn được điểm cao.
Q: Chân trời 50% là 2 giờ nghĩa là gì?
A: Với loại đề trong bộ, việc mà chuyên gia cần 2 giờ được dự đoán agent làm đạt một nửa số lần. Không phải agent chạy được 2 giờ.
Q: Trước khi chạy model, nên cho bộ chấm chấm thử những ai?
A: Lời giải mẫu và một cách khác cũng đúng (phải đạt); kẻ không làm gì, kẻ đi tắt và kẻ phá dữ liệu (phải trượt).
Q: Bộ hồi quy và bộ năng lực khác nhau thế nào?
A: Hồi quy: đề đã làm được, phải gần 100%, tụt là báo động. Năng lực: đề còn khó, điểm thấp, dùng để thấy tiến bộ.
```
