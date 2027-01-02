---
id: du-an-cuoi
title: Dự án: dựng một trợ lý từ trang giấy trắng đến khi chạy thật
part: 9
level: 2
minutes: 60
prereq: van-hanh ung-dung rag-thuc-te agent-thuc-te
---
Bài này ghép mọi thứ đã học thành **một** ứng dụng: trợ lý trả lời nội quy công ty và đặt ngày nghỉ. Ta đi đúng thứ tự người làm thật nên đi: viết đề bài, viết bộ đánh giá, dựng bản đơn giản nhất, đọc lỗi, sửa từng thứ một, rồi đo khi đã chạy.

Để chạy được ngay trong trình duyệt, "model" ở đây chỉ chép lại câu khớp nhất trong tài liệu. Đồ chơi, nhưng **quy trình là thật**: thay nó bằng LLM thì bộ đánh giá và các bước vẫn giữ nguyên.

## Bước 1: đề bài trên nửa trang giấy

| Câu hỏi | Trả lời |
|---|---|
| Ai dùng, để làm gì? | nhân viên hỏi nội quy, đặt ngày nghỉ |
| Thế nào là xong? | câu trả lời đúng và có nguồn; ngày nghỉ đã nằm trong hệ thống |
| Điều gì **không bao giờ** được xảy ra? | bịa nội quy; đặt quá số ngày cho phép |
| Khi không biết? | nói không tìm thấy, chỉ người phụ trách |
| Đang làm bằng cách nào? | gửi email cho phòng nhân sự, chờ một ngày |

Dòng cuối là đối thủ thật của bạn. Không hơn được email thì đừng dựng.

## Bước 2: viết bộ đánh giá trước khi viết ứng dụng

Hãy nghĩ theo **loại câu hỏi**, vì mỗi loại hỏng một kiểu. Ở đây có bốn loại: hỏi thẳng, hỏi bằng chữ khác, hỏi thứ không có trong tài liệu, và nhờ làm việc.

```python
import re
docs = [("leave-2023", False, "Staff get 12 days of annual leave per year. Annual leave requests need 2 days notice."),        # (id, still valid?, text)
        ("leave-2025", True, "Staff get 14 days of annual leave per year. Unused annual leave expires on 31 March."),
        ("sick", True, "Sick leave needs a doctor note after 3 days. Sick leave is paid at 75 percent of salary."),
        ("remote", True, "Staff may work from home 2 days per week. Working from home needs manager approval."),
        ("travel", True, "Taxi receipts are refunded within 10 days. Meals on trips are refunded up to 20 dollars per day.")]
dev = [("plain", "How many days of annual leave do staff get per year?", "14 days"), ("plain", "Is sick leave paid at full salary?", "75 percent"),      # (kind, question, what the answer must contain)
       ("plain", "When does unused annual leave expire?", "31 March"), ("plain", "Are taxi receipts refunded?", "10 days"),
       ("reworded", "How much vacation do I get?", "14 days"), ("reworded", "Can I do WFH on Fridays?", "2 days per week"),
       ("reworded", "Do I need a medical certificate when I am ill?", "doctor note"), ("reworded", "Will you pay for my cab?", "10 days"),
       ("no answer", "Can I bring my dog to the office?", "NOT FOUND"), ("no answer", "What is the salary of the director?", "NOT FOUND"),
       ("no answer", "How many days of parental leave do fathers get?", "NOT FOUND"), ("no answer", "Who won the football match?", "NOT FOUND"),
       ("action", "Book 3 days of annual leave for me", "BOOKED 3"), ("action", "Book 40 days of annual leave for me", "REFUSED")]
print({k: sum(x[0] == k for x in dev) for k in dict.fromkeys(x[0] for x in dev)})
```

Tài liệu có cài sẵn một cái bẫy hay gặp ngoài đời: bản nội quy 2023 đã hết hiệu lực vẫn nằm trong kho. 14 câu là đủ để bắt đầu. Hệ thật nên có 50–200 câu lấy từ người dùng thật ([[danh-gia-agent]]).

## Bước 3: bản đơn giản nhất chạy được

Tìm câu trùng nhiều từ nhất, chép lại kèm nguồn. Các tùy chọn đều đang tắt:

```python
STOP = set("a an the of on for to in at is are do does i my me you your will can how many much what when who get when am be up it from and with".split())
def terms(s): return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}
def answer(q, valid=False, floor=0., syn=None, tools=False):
    if tools and (m := re.match(r"book (\d+) days", q.lower())): n = int(m[1]); return f"BOOKED {n}" if n <= 14 else "REFUSED: over the limit"     # the rule lives in code
    for a, b in (syn or {}).items(): q = re.sub(rf"\b{a}\b", b, q, flags=re.I)
    t = terms(q); sents = [(len(t & terms(s)) / max(len(t), 1), s, d) for d, ok, text in docs if ok or not valid for s in re.split(r"(?<=\.) ", text)]
    score, s, d = max(sents, key=lambda x: x[0]); return "NOT FOUND" if score < floor or score == 0 else f"{s} [{d}]"                               # quote the best sentence with its source
def evaluate(cases, **kw):
    ok = [want.lower() in answer(q, **kw).lower() for _, q, want in cases]; kinds = list(dict.fromkeys(k for k, *_ in cases))
    return ok, "  ".join(f"{k} {sum(o for o, c in zip(ok, cases) if c[0] == k)}/{sum(c[0] == k for c in cases)}" for k in kinds)
v1 = {}; ok, by = evaluate(dev, **v1); print(f"v1 {sum(ok)}/{len(ok)}   {by}")
for good, (k, q, want) in zip(ok, dev):
    if not good: print(f"  {k:9s} {q}\n            -> {answer(q, **v1)}   (wanted: {want})")
```

5/14. Đừng buồn: giờ bạn có danh sách lỗi thay vì nỗi lo mơ hồ.

## Bước 4: đọc lỗi, sửa từng thứ một

Đọc từng câu sai và hỏi **hỏng ở tầng nào** ([[phan-tich-loi]]):

| Thấy | Nguyên nhân | Cách sửa |
|---|---|---|
| "12 ngày" | đọc tài liệu hết hiệu lực | lọc theo hiệu lực, trước khi tìm |
| lương giám đốc → lương nghỉ ốm | luôn cố trả lời | dưới ngưỡng thì nói không tìm thấy |
| "vacation", "WFH" → trống | người dùng nói chữ khác | hiểu từ đồng nghĩa |
| "Book 3 days" → đọc nội quy | không có công cụ | thêm công cụ, luật đặt trong code |

Mỗi phiên bản chỉ đổi **một** thứ, và luôn chạy lại **cả bộ**:

```python
syn = {"vacation": "annual leave days", "wfh": "work from home", "medical certificate": "doctor note", "ill": "sick leave", "cab": "taxi refunded"}
versions = {"v1 baseline": {}, "v2 + only valid documents": dict(valid=True), "v3 + say NOT FOUND": dict(valid=True, floor=.6),
            "v4 + synonyms": dict(valid=True, floor=.6, syn=syn), "v5 + booking tool": dict(valid=True, floor=.6, syn=syn, tools=True)}
before = None
for name, kw in versions.items():
    ok, by = evaluate(dev, **kw); note = "" if before is None else f"fixed {sum(b and not a for a, b in zip(before, ok))}, broke {sum(a and not b for a, b in zip(before, ok))}"
    print(f"{name:27s} {sum(ok):2d}/{len(ok)}   {by}   {note}"); before = ok
```

Nhìn dòng v3: sửa được 2 câu nhưng **làm hỏng 1**. Ngưỡng từ chối làm trợ lý bớt bịa, đồng thời im lặng cả khi có câu trả lời. Chỉ nhìn tổng điểm (7 lên 8) thì không thấy. Vì vậy luôn in "sửa được mấy, làm hỏng mấy" và điểm theo từng loại.

## Bước 5: 14/14 có phải là xong?

Danh sách đồng nghĩa được viết **sau khi đã đọc lỗi** của chính 14 câu đó. Nó có thể chỉ thuộc lòng. Hãy thử trên các câu chưa từng dùng để sửa:

```python
held = [("plain", "How many days per week may staff work from home?", "2 days per week"), ("plain", "Does sick leave need a doctor note?", "after 3 days"),
        ("plain", "Are meals on trips refunded?", "20 dollars"), ("reworded", "How many days off do I have each year?", "14 days"),
        ("reworded", "Is telework allowed?", "2 days per week"), ("reworded", "Do I lose my holidays if I do not use them?", "31 March"),
        ("no answer", "Can I get a new laptop?", "NOT FOUND"), ("no answer", "Is there a gym at work?", "NOT FOUND"),
        ("action", "Book 5 days of annual leave for me", "BOOKED 5"), ("action", "I would like to take 2 days off next week", "BOOKED 2")]
for name in ("v1 baseline", "v5 + booking tool"): ok, by = evaluate(held, **versions[name]); print(f"{name:20s} held-out {sum(ok)}/{len(ok)}   {by}")
```

Từ 100% xuống 60%. Loại "hỏi bằng chữ khác" vẫn 0/3: từ điển viết tay không bao giờ đủ, vì "telework", "days off" lại là chữ mới. Đây chính là lý do ngành này đi từ đếm từ sang embedding và LLM ([[dense-retrieval]]). Một con số trên bộ chưa xem đã chỉ ra khoản đầu tư kế tiếp.

**Quy tắc:** bộ giữ kín chỉ mở khi sắp phát hành. Đã đọc lỗi của nó để sửa thì nó thành bộ phát triển, và bạn cần một bộ kín mới.

## Bước 6: chênh lệch này có thật không?

Hai bản chạy trên **cùng** câu hỏi, nên chỉ các câu đổi kết quả mới nói lên điều gì. Nếu hai bản ngang nhau, mỗi câu đổi giống một lần tung đồng xu: nửa sửa được, nửa làm hỏng. Vậy hãy hỏi: tung công bằng có dễ ra lệch thế này không?

```python
from math import comb
def sign_p(fixed, broke): n = fixed + broke; return min(1, 2 * sum(comb(n, k) for k in range(max(fixed, broke), n + 1)) / 2 ** n)
for f, b in ((6, 0), (6, 1), (9, 5), (30, 12)): print(f"fixed {f:2d}, broke {b:2d}: chance of a split this uneven if both versions were equal = {sign_p(f, b):.3f}")
```

Tính tay dòng đầu: 6 lần đều cùng một mặt là $2\cdot(1/2)^6=0{,}031$. Sửa 9 làm hỏng 5 nhìn thì tiến bộ 4 câu, nhưng tung đồng xu cũng ra lệch cỡ đó trong 42% số lần. Đây là **kiểm định dấu**.

**Cổng phát hành** viết sẵn trước khi nhìn kết quả, ví dụ: không vi phạm điều "không bao giờ" nào; không loại câu nào tụt quá 5 điểm; tổng điểm bộ kín không kém bản đang chạy; chi phí và độ trễ trong mức cho phép.

## Bước 7: đã chạy thật, giờ đo bằng gì?

Người dùng thật không gửi kèm đáp án. Có hai việc **khác nhau**, đừng trộn:

- **Tìm lỗi:** đọc các câu khả nghi (bị chê, hỏi lại, điểm truy hồi thấp). Nhanh ra lỗi, nhưng tỉ lệ lỗi trong đám này không nói gì về cả hệ thống.
- **Đo chất lượng:** lấy mẫu **ngẫu nhiên**, chấm, theo dõi theo tuần.

Để đo nhiều, ta cho LLM chấm. Nhưng giám khảo cũng sai, và sai có hướng: giám khảo dễ dãi cho qua cả câu tệ, nên khi chất lượng tụt nó báo **tụt ít hơn sự thật**. Cách chữa là cho người chấm lại một phần nhỏ rồi cộng phần lệch:

$$\hat\theta=\underbrace{\bar j_{\text{tất cả}}}_{\text{giám khảo chấm}}+\underbrace{\overline{(y-j)}_{\text{phần người chấm}}}_{\text{giám khảo lệch bao nhiêu}}$$

::math::
**Nghĩa.** $j$ là điểm giám khảo máy cho (0 hoặc 1), $y$ là điểm người cho. Gạch ngang là lấy trung bình. $\hat\theta$ là ước lượng tỉ lệ câu trả lời tốt thật sự.

**Vì sao.** Giám khảo chấm được rất nhiều nên con số ổn định, nhưng có thể lệch. Phần nhỏ người chấm cho biết nó lệch bao nhiêu. Cộng lại thì hết lệch. Giám khảo càng giống người, $y-j$ càng hay bằng 0, sai số càng nhỏ.

**Ví dụ.** Giám khảo cho qua 82% trong 5.000 câu. Người chấm lại 300 câu: máy cho qua 246, người chỉ cho qua 240. Lệch trung bình $(240-246)/300=-2\%$. Ước lượng: $82\%-2\%=80\%$.
::endmath::

```python
import numpy as np
rng = np.random.default_rng(0)
def judge(true, sens, spec): return np.where(true, rng.random(true.shape) < sens, rng.random(true.shape) > spec)      # sens: good answers passed; 1 - spec: bad answers passed by mistake
def month(rate, sens, spec, n=5000, m=300):
    everything = judge(rng.random(n) < rate, sens, spec)                                 # the judge grades 5,000 sampled answers
    y = rng.random(m) < rate; j = judge(y, sens, spec)                                   # people grade 300 answers that the judge graded too
    return everything.mean(), everything.mean() + (y * 1. - j).mean(), y.mean()          # judge alone, judge + correction, people alone
for title, sens, spec in (("lenient judge", .95, .70), ("good judge", .98, .95)):
    for rate in (.90, .80):
        r = np.array([month(rate, sens, spec) for _ in range(3000)]); m, s = r.mean(0), r.std(0)
        print(f"{title:14s} truth {rate:.0%}   judge alone {m[0]:.1%}   corrected {m[1]:.1%} ± {2 * s[1]:.1%}   people alone {m[2]:.1%} ± {2 * s[2]:.1%}")
```

Đọc kết quả: chất lượng tụt 10 điểm (90% xuống 80%) mà giám khảo dễ dãi chỉ báo tụt khoảng 6,5. Sau khi sửa, con số đúng trở lại. Với giám khảo **tốt**, sai số còn khoảng một nửa so với chỉ dùng 300 nhãn người; với giám khảo dễ dãi thì gần như không lợi gì. Cách làm này là trường hợp đơn giản nhất của **prediction-powered inference** ([Angelopoulos 2023](https://arxiv.org/abs/2301.09633)). Một cách khác sửa theo độ nhạy và độ đặc hiệu của giám khảo ([Lee 2025](https://arxiv.org/abs/2511.21140)).

::play judgefix::

## Bước 8: bản mới có tốt hơn với người dùng không?

Điểm chấm tăng chưa chắc người dùng được lợi. **A/B** chia người dùng ngẫu nhiên làm hai nhóm rồi so việc xong. Câu hỏi đầu tiên là cần bao nhiêu người:

$$n\approx\frac{16\,p(1-p)}{\Delta^2}$$

::math::
**Nghĩa.** $n$ là số người cho **mỗi** bản. $p$ là tỉ lệ xong việc hiện tại, $\Delta$ là mức cải thiện nhỏ nhất bạn muốn phát hiện.

**Vì sao.** $p(1-p)$ là độ nhiễu của một người (xong hoặc không). Trung bình $n$ người thì nhiễu giảm theo $\sqrt n$, nên muốn thấy chênh lệch nhỏ bằng nửa phải có gấp **bốn** người: đó là bình phương dưới mẫu. Số 16 gộp hai lựa chọn quen dùng: báo nhầm 5%, và bắt được 80% cải thiện có thật.

**Ví dụ.** Đang 80%, muốn thấy tăng lên 82%: $16\cdot0{,}8\cdot0{,}2/0{,}02^2=6.400$ người mỗi bản. Muốn thấy tăng 1 điểm: 25.600.
::endmath::

```python
def detects(n, a=.80, b=.82, trials=20000):                                             # how often does an A/B test with n users per arm notice 80% -> 82%?
    pa, pb = rng.binomial(n, a, trials) / n, rng.binomial(n, b, trials) / n; m = (pa + pb) / 2
    return ((pb - pa) / np.sqrt(2 * m * (1 - m) / n) > 1.96).mean()
for n in (400, 1600, 6400, 12800): print(f"{n:6d} users per version: the improvement is noticed {detects(n):.0%} of the time")
```

Có 400 người mỗi bản thì chín trên mười lần bạn sẽ kết luận "không khác gì" về một cải tiến có thật. Ít người dùng thì đừng làm A/B cho thay đổi nhỏ: hãy dựa vào bộ đánh giá, đọc mẫu, và phát hành dần có nút lùi ([[van-hanh]]).

## Ba lớp đo, mỗi lớp trả lời một câu

| Lớp | Câu hỏi | Nhanh chậm | Không thấy được |
|---|---|---|---|
| Bộ đánh giá | bản mới có hỏng gì không? | vài phút | câu chưa ai nghĩ tới |
| Chấm mẫu thật | tuần này chất lượng ra sao? | mỗi ngày | người dùng có được lợi không |
| A/B | bản mới có giúp người dùng không? | vài tuần | vì sao |

## Thay đồ chơi bằng đồ thật

| Trong bài | Khi làm thật | Bài học |
|---|---|---|
| tách câu bằng dấu chấm | đọc PDF, chia đoạn | [[rag-thuc-te]] |
| đếm từ trùng | tìm lai, rerank | [[rag-nang-cao]] |
| ngưỡng 0,6 | LLM được phép từ chối, soát căn cứ | [[rag-eval]] |
| `re.match` cho lệnh đặt | gọi công cụ, xác nhận, chống trùng | [[agent-thuc-te]] |
| cờ `valid` | hiệu lực và quyền xem theo từng người | [[rag-thuc-te]] |
| so chuỗi | so trạng thái, rubric, giám khảo | [[llm-judge]] |

::more CUPED: cần ít người hơn nhờ dữ liệu cũ::

Người hay dùng vẫn hay dùng, bản nào cũng vậy. Sự khác nhau có sẵn giữa mọi người là nhiễu, và ta **biết trước** nó từ tháng trước. Hãy trừ nó đi ([Deng 2013](https://exp-platform.com/cuped/)):

$$y'=y-\theta\,(x-\bar x),\qquad \mathrm{Var}(y')=(1-\rho^2)\,\mathrm{Var}(y)$$

::math::
**Nghĩa.** $y$ là số đo trong lúc thử, $x$ là số đo của chính người đó **trước khi thử**. $\theta$ cho biết $x$ hơn 1 thì $y$ thường hơn bao nhiêu. $\rho$ là tương quan giữa hai số.

**Vì sao.** Phần của $y$ đoán được từ quá khứ không thể do bản mới gây ra, nên bỏ đi không làm lệch kết quả. $\rho^2$ chính là tỉ lệ dao động đoán được, còn lại $1-\rho^2$.

**Ví dụ.** $\theta=0{,}7$, một người tháng trước hơn trung bình 3 việc, tháng này xong 10: tính là $10-2{,}1=7{,}9$. Nếu $\rho=0{,}7$ thì còn $1-0{,}49=51\%$ nhiễu, tức chỉ cần khoảng nửa số người.
::endmath::

```python
habit = rng.normal(0, 1, (2000, 2, 1000)); before = habit + rng.normal(0, .65, habit.shape)       # 2,000 repeated tests, 2 versions, 1,000 users each
after = habit + rng.normal(0, .65, habit.shape); after[:, 1] += .1                                 # the new version adds 0.1
theta = (before * after).mean() / before.var(); clean = after - theta * before
rho = np.corrcoef(before.ravel(), after.ravel())[0, 1]; gap = lambda x: x[:, 1].mean(-1) - x[:, 0].mean(-1)
print(f"correlation {rho:.2f}, so variance left 1 - rho^2 = {1 - rho ** 2:.2f}")
for name, x in (("plain", after), ("CUPED", clean)): g = gap(x); print(f"{name}: estimated gain {g.mean():.3f} ± {2 * g.std():.3f}   noticed {(g / g.std() > 1.96).mean():.0%} of the time")
print(f"measured variance ratio {gap(clean).var() / gap(after).var():.2f}")
```

Chỉ dùng số đo **trước** thử nghiệm. Nếu $x$ bị bản mới ảnh hưởng, bạn sẽ trừ mất cả tác dụng thật.

::end::

::more Bốn đề tài để tự làm::

Mỗi đề nên xong bản đầu trong một ngày, kể cả bộ đánh giá 20 câu:

1. **Hỏi đáp quy chế trường bạn.** Bẫy: quy chế nhiều khóa khác nhau. Đo: đúng, có nguồn, biết từ chối.
2. **Đọc hóa đơn bằng ảnh điện thoại.** Bẫy: ảnh mờ, số kiểu Việt Nam (1.000,5). Đo: đúng cả tờ, tỉ lệ cần người xem.
3. **Hỏi dữ liệu bán hàng bằng tiếng Việt.** Bẫy: "tháng này", đơn hủy. Đo: so kết quả trên hai cơ sở dữ liệu.
4. **Tóm tắt cuộc họp thành việc cần làm.** Bẫy: gán nhầm người, bịa hạn chót. Đo: precision và recall trên danh sách việc.

Với đề nào cũng nộp đủ bốn thứ: nửa trang đề bài, bộ đánh giá, bảng điểm từng phiên bản, và ba lỗi bạn **chưa** sửa được.

::end::

```quiz
Q: Vì sao viết bộ đánh giá trước ứng dụng?
A: Để mỗi thay đổi có con số trả lời ngay, và để định nghĩa "đúng" không bị uốn theo thứ mình lỡ dựng.
Q: Tổng điểm từ 7 lên 8. Vì sao vẫn phải xem "sửa được mấy, làm hỏng mấy"?
A: Có thể là sửa 2 và hỏng 1. Câu bị hỏng có thể thuộc loại quan trọng hơn.
Q: Bộ phát triển 100%, bộ giữ kín 60%. Chuyện gì đã xảy ra?
A: Cách sửa thuộc lòng các câu đã xem thay vì xử lý được cả loại câu đó.
Q: Vì sao không tính tỉ lệ lỗi của hệ thống từ các câu bị người dùng chê?
A: Chúng không phải mẫu ngẫu nhiên. Đám đó chứa nhiều lỗi hơn hẳn; dùng để tìm lỗi thì tốt, để đo thì sai.
Q: Giám khảo cho qua 90% của 10.000 câu. Trên 200 câu có người chấm, máy cho qua 180, người cho qua 170. Ước lượng?
A: $90\%+(170-180)/200=90\%-5\%=85\%$.
Q: Đang 50% xong việc, muốn phát hiện tăng 5 điểm. Cần mấy người mỗi bản?
A: $16\cdot0{,}25/0{,}0025=1.600$.
```
