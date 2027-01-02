---
id: ngon-ngu-hoc
title: Model có hiểu ngôn ngữ như người? Surprisal, cặp tối thiểu, tâm trí
part: 8
level: 2
minutes: 45
prereq: ngram cu-phap y-nghia
---
Điểm benchmark cho biết model làm được **việc** gì. Ngôn ngữ học và tâm lý học hỏi câu khác: model biết **quy tắc** nào, và nó có xử lý câu giống người không? Bài này gom các phép thử của hai ngành đó, kèm những cách chúng đánh lừa ta.

## Surprisal: từ bất ngờ thì đọc lâu

$$S(w_i)=-\log_2P(w_i\mid w_1\dots w_{i-1})$$

::math::
**Nghĩa.** Từ $w_i$ bất ngờ bao nhiêu bit, khi đã đọc mọi từ đứng trước nó.

**Vì sao.** Mỗi bit là một lần giảm một nửa khả năng. Từ đoán được gần chắc thì không mang tin mới, đầu óc gần như không phải làm gì.

**Ví dụ.** Từ có xác suất $1/2$: 1 bit. $1/8$: 3 bit. $1/1024$: 10 bit. Xác suất nhỏ đi 128 lần mà surprisal chỉ từ 3 lên 10.
::endmath::

Đây chính là loss của mô hình ngôn ngữ, tính bằng bit ([[ngram]]). **Thuyết surprisal** (Hale 2001, Levy 2008): công sức hiểu một từ tỉ lệ với $S$. Người ta đo công sức bằng thời gian đọc từng từ hoặc thời gian mắt dừng lại.

**Câu vườn hồng** (garden path) là phép thử nổi tiếng: *The horse raced past the barn **fell***. Người đọc tưởng *raced* là động từ chính ("con ngựa chạy"), đến *fell* thì vỡ: đúng ra là "con ngựa **bị thúc chạy** qua chuồng đã ngã".

Tính surprisal từ một kho nhỏ các câu có thể xảy ra: $P(\text{tiền tố})$ là tổng xác suất mọi câu bắt đầu như thế, và $S(w_i)=\log_2\frac{P(w_1..w_{i-1})}{P(w_1..w_i)}$.

```python
import math
def world(reduced):                                             # invented sentence probabilities
    W = {"the horse raced past the barn .": .60, "the horse raced past the barn quickly .": .30, "the horse that was raced past the barn fell .": .05, "the horse ridden past the barn fell .": .05}
    W["the horse raced past the barn fell ."] = reduced; Z = sum(W.values()); return {tuple(s.split()): p / Z for s, p in W.items()}
def surprisal(sentence, W):
    w = tuple(sentence.split()); P = [sum(p for s, p in W.items() if s[:i] == w[:i]) for i in range(len(w) + 1)]
    return [(w[i], math.log2(P[i] / P[i + 1])) for i in range(len(w))]
W = world(reduced=.002)
for s in ("the horse raced past the barn fell .", "the horse ridden past the barn fell ."):
    print("  ".join(f"{w}:{b:.1f}" for w, b in surprisal(s, W)))
```

Cùng từ *fell*: gần 9 bit khi câu nhập nhằng, 0 bit khi *ridden* đã báo trước. Cú sốc không nằm ở từ mà ở việc phải **bỏ cách hiểu đang tin**.

::play surprisal::

**Model càng giỏi, càng ít giống người?** Với model nhỏ, perplexity giảm thì surprisal khớp thời gian đọc tốt hơn. Nhưng Oh & Schuler (2022) thấy chiều ngược lại ở họ GPT-Neo và OPT: model lớn hơn khớp **kém** hơn, vì nó nhớ quá nhiều nên không ngạc nhiên trước tên riêng như người. Một nghiên cứu tiếp theo (2023) thấy độ khớp tốt nhất ở khoảng **hai tỷ** token huấn luyện.

Người còn khác ở **trí nhớ**: ta quên dần đầu câu. *Lossy-context surprisal* (Futrell và cộng sự 2020) tính bất ngờ trên một bản ghi nhớ đã mờ, nhờ đó giải thích được cả lỗi khi phụ thuộc quá dài. Một giải bài báo hay nhất ACL 2026 tiếp nối hướng này: mã hóa trí nhớ sao cho tiết kiệm nguồn lực.

## Cặp tối thiểu: hỏi mà không cần hỏi

Muốn biết model có biết ngữ pháp, đừng hỏi "câu này đúng không?" mà so xác suất hai câu chỉ khác nhau một chỗ:

$$P(\text{The keys to the cabinet \textbf{are} here})\overset{?}{>}P(\text{The keys to the cabinet \textbf{is} here})$$

::math::
**Nghĩa.** Model có cho câu đúng ngữ pháp xác suất cao hơn câu sai không? Dấu $?$ trên $>$ nghĩa là "đây là điều cần kiểm tra".

**Vì sao.** Xác suất của một câu phụ thuộc đủ thứ: độ dài, từ hiếm, chủ đề. Hai câu chỉ khác **một chỗ** nên mọi thứ khác triệt tiêu, còn lại đúng quy tắc cần thử.

**Ví dụ.** Model cho câu *are* xác suất $3\cdot10^{-9}$, câu *is* $10^{-9}$. Cả hai đều cực nhỏ, không sao: câu đúng cao gấp 3, tính là đạt. Làm trên 1.000 cặp rồi đếm tỉ lệ đạt; 50% là đoán bừa.
::endmath::

**BLiMP** (2019) có 67 bộ, mỗi bộ 1.000 cặp: tương hợp số, từ phân cực phủ định (*ever* cần phủ định), "đảo" cú pháp (chỗ không rút từ ra hỏi được)… Ưu điểm: chạy được với model base, không phụ thuộc lời nhắc.

Bẫy lớn nhất: điểm trung bình che mất **vì sao** đúng. *Cabinet* đứng giữa là **danh từ gây nhiễu**; model chỉ nhìn từ gần nhất vẫn đúng khi nó cùng số với chủ ngữ.

```python
import random
from collections import Counter
random.seed(0)
def sample(p_same):
    subj = random.choice("SP"); near = subj if random.random() < p_same else "PS"["SP".index(subj)]; return subj, near       # S = singular, P = plural
train = [sample(.85) for _ in range(5000)]
near_only = Counter((n, s) for s, n in train); head = Counter((s, s) for s, n in train)                                        # the verb always agrees with the subject
def accuracy(table, col, test): return sum(table[x[col], x[0]] > table[x[col], "PS"["SP".index(x[0])]] for x in test) / len(test)
tests = {"natural mix": [sample(.85) for _ in range(2000)], "nouns match": [sample(1) for _ in range(500)], "nouns differ": [sample(0) for _ in range(500)]}
print("test set       nearest noun   true subject")
for name, t in tests.items(): print(f"{name:14s} {accuracy(near_only, 1, t):10.0%} {accuracy(head, 0, t):14.0%}")
```

Luật sai được khoảng 85% trên dữ liệu tự nhiên và **0%** đúng chỗ cần đo. Vì vậy Linzen và cộng sự (2016) báo cáo riêng theo số danh từ gây nhiễu. Khi hai câu khác độ dài, tổng log xác suất còn thiên vị câu ngắn; hãy giữ cặp dài bằng nhau.

## Nghĩa của kết cấu và của thể

- **Ngữ pháp kết cấu** (construction grammar): khuôn câu tự nó mang nghĩa. *She sneezed the napkin off the table* hiểu được dù *sneeze* không có tân ngữ; khuôn "làm cho vật di chuyển" cho nó nghĩa đó.
- **Thể** (aspect): *đang chạy* → *đã chạy* là suy ra được; *đang xây nhà* → *đã xây xong nhà* thì **không**. Đó là **nghịch lý chưa hoàn thành** (imperfective paradox).

Bài đoạt giải ACL 2026 (arXiv 2601.09373) cho các model mở làm phép thử thứ hai và kết luận chúng hay tự cho rằng việc đã xong. Vài tháng sau, một bài khác (2608.25005) soát lại bộ dữ liệu: 76% câu ở nhóm chính không nói rõ là việc chưa xong, nên câu trả lời "sai" của model có khi hợp lý. Bài học chung: **soát phép thử trước khi kết luận về model** ([[benchmark]]).

## Tâm trí: biết người khác tin gì

**Theory of mind** là hiểu rằng người khác có niềm tin riêng, có thể sai. Phép thử kinh điển Sally–Anne: Sally cất bi vào giỏ rồi đi; Anne chuyển bi sang hộp. Sally về sẽ tìm ở đâu? Đáp án đúng là **giỏ**, nơi cô ấy *tin*, không phải nơi bi *đang ở*.

```python
def story(events):
    where, belief, present = None, {}, {"Sally", "Anne"}
    for who, act, arg in events:
        if act == "leave": present.discard(who)
        elif act == "return": present.add(who)                   # returning does not reveal the hidden move
        elif act == "move": where = arg; belief.update({p: arg for p in present})
        elif act == "tell": belief[arg] = where
    return where, belief
base = [("Sally", "move", "basket"), ("Sally", "leave", ""), ("Anne", "move", "box"), ("Sally", "return", "")]
controls = {"false belief": base, "she never left": [e for e in base if e[1] not in ("leave", "return")], "Anne told her": base + [("Anne", "tell", "Sally")]}
for name, ev in controls.items(): where, b = story(ev); print(f"{name:15s} marble in {where:6s} Sally looks in {b['Sally']}")
```

Kosinski dùng 40 bài, mỗi bài gồm tám kịch bản **đối chứng** như trên và phải đúng tất cả: GPT-4 bản 6/2023 giải 75%, ngang trẻ sáu tuổi. **FANToM** (2023) đặt câu hỏi trong hội thoại có người ra vào, hỏi cùng một điều bằng nhiều dạng, và model khi đó kém người rõ rệt. Đúng một dạng mà sai dạng kia là dấu hiệu của **khớp mẫu**, không phải hiểu.

## Model như người tham gia thí nghiệm

Có thể đem nguyên thí nghiệm tâm lý ra hỏi LLM. Ví dụ chọn khi có rủi ro: chắc chắn nhận 3.000, hay 80% nhận 4.000? Kỳ vọng của vế sau cao hơn (3.200) nhưng đa số người chọn chắc chắn. **Lý thuyết triển vọng** (Kahneman & Tversky) mô tả điều đó: giá trị cong, mất đau hơn được, xác suất bị bóp méo.

```python
def value(x): return x**.88 if x >= 0 else -2.25 * (-x)**.88
def weight(p, g): return p**g / (p**g + (1 - p)**g)**(1 / g)
def human(x, p): return weight(p, .61 if x >= 0 else .69) * value(x)
for sure, risky, p in ((3000, 4000, .8), (-3000, -4000, .8), (5, 5000, .001), (-5, -5000, .001)):
    ev = "gamble" if p * risky > sure else "same" if abs(p * risky - sure) < 1e-9 else "sure"
    print(f"sure {sure:6d} or {p:.1%} of {risky:6d}:  expected value says {ev:7s} people lean to {'gamble' if human(risky, p) > human(sure, 1) else 'sure'}")
```

Người né rủi ro khi được, liều khi mất, và ngược lại với xác suất rất nhỏ: mua cả vé số lẫn bảo hiểm. Nghiên cứu trên 20 LLM (ACL 2026, arXiv 2602.15173): model **suy luận** gần với tính kỳ vọng và ít bị cách diễn đạt chi phối; model **hội thoại** thì nhạy với thứ tự và cách diễn đạt, hơi giống người hơn.

Dùng LLM **thay** người khảo sát thì phải dè dặt: câu trả lời ít đa dạng hơn người thật, đổi theo lời nhắc, và model có thể đã đọc chính thí nghiệm đó.

::more Người và máy trả lời khác nhau ở cấu trúc nào?::

**DiscoTrace** ([Srikanth 2026](https://arxiv.org/abs/2604.15140), giải bài báo hay nhất EMNLP 2026) biến mỗi câu trả lời thành chuỗi **hành động diễn ngôn** (trả lời thẳng, nêu ví dụ, đặt điều kiện, sửa lại câu hỏi…), dựng trên cây cấu trúc tu từ RST. So chín cộng đồng hỏi đáp: mỗi nơi có thói quen riêng, còn LLM thì viết **gần như một kiểu**, kể cả khi được đưa quy tắc của cộng đồng đó. LLM cũng thích phủ rộng, trả lời cả những cách hiểu câu hỏi mà người thường bỏ qua. Bài học: giống người ở từng câu chưa phải giống người ở cách tổ chức bài.

::end::

## Trẻ em học bằng bao nhiêu chữ?

| | Lượng chữ | Ghi chú |
|---|---|---|
| Trẻ em | dưới ~100 triệu từ | có hình ảnh, người đáp lại |
| **BabyLM** (cuộc thi) | 10 hoặc 100 triệu từ | cố định dữ liệu, thi xem ai học hiệu quả nhất |
| LLM | gấp 1.000–10.000 lần trẻ em | |

- **Nghèo kích thích** (Chomsky): dữ liệu trẻ nghe quá ít để học ngữ pháp, nên phải có sẵn khung bẩm sinh. LLM cho thấy học được rất nhiều từ dữ liệu, nhưng với lượng dữ liệu trẻ em không có; vì thế BabyLM mới là phép thử công bằng hơn.
- **Ngôn ngữ bất khả** (2024): GPT-2 nhỏ học các thứ tiếng nhân tạo phi tự nhiên (xáo từ, quy tắc đếm vị trí) **khó hơn** tiếng Anh. Kết quả này phản bác ý "LLM học gì cũng như nhau".
- **Mật độ thông tin đều** (UID): người nói có xu hướng dàn đều surprisal, thêm từ đệm trước chỗ khó. Cùng ý đó, **từ hay dùng thì ngắn** (Zipf).

```quiz
Q: Surprisal của một từ là gì và dự đoán điều gì ở người?
A: Âm log xác suất của từ khi biết các từ trước; từ có surprisal cao thường được đọc lâu hơn.
Q: Vì sao model lớn lại khớp thời gian đọc của người kém hơn?
A: Nó nhớ quá nhiều nên không ngạc nhiên ở những chỗ người ngạc nhiên, như tên riêng.
Q: Vì sao phải báo cáo riêng các câu có danh từ gây nhiễu khác số?
A: Luật "nhìn danh từ gần nhất" vẫn đạt điểm trung bình cao nhưng sai hết ở nhóm đó.
Q: Phép thử niềm tin sai cần đối chứng nào?
A: Bản gần giống mà đáp án đổi, ví dụ nhân vật không rời đi hoặc đã được báo; model phải đúng tất cả.
Q: Model trả lời "sai" trên một bộ dữ liệu ngôn ngữ học thì nên kiểm gì trước?
A: Kiểm chính bộ dữ liệu: câu có thật sự chỉ có một đáp án, và người bản ngữ có đồng ý không.
```
