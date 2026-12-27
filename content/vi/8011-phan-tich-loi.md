---
id: phan-tich-loi
title: Đọc lỗi trước khi đo: mã hóa mở, decision model, và khi bộ chấm sai
part: 8
level: 2
minutes: 45
prereq: do-do-phan-loai llm-judge
---
Phần lớn bài về đánh giá bắt đầu bằng độ đo. Người làm sản phẩm thì bắt đầu từ chỗ khác: **mở nhật ký ra đọc**. Bài này theo thứ tự đó: tìm xem hỏng kiểu gì, dựng bộ chấm rẻ cho từng kiểu, chọn ngưỡng, rồi soi lại chính bộ chấm.

## Phân tích lỗi: mượn từ nghiên cứu định tính

[Hamel Husain](https://hamel.dev/blog/posts/evals-faq/) gọi đây là việc quan trọng nhất trong đánh giá, và mượn quy trình của khoa học xã hội:

1. **Gom vết** (trace): cả phiên làm việc, gồm lời gọi công cụ. Khoảng 100 vết đa dạng.
2. **Mã hóa mở** (open coding): tự đọc ít nhất 30 vết, ghi tự do "chỗ này sai gì". Ghi lỗi **đầu tiên** trong chuỗi, vì lỗi sau thường do nó kéo theo.
3. **Mã hóa trục** (axial coding): gom ghi chú thành một bảng loại lỗi rồi **đếm**.
4. Lặp đến khi đọc thêm không ra loại lỗi mới (**bão hòa lý thuyết**).

Vì sao không viết rubric trước? Vì bạn chưa biết ứng dụng của mình hỏng kiểu gì. Các điểm chung chung như "hữu ích 4,2/5" thường không trỏ vào lỗi nào sửa được.

**Đúng/sai thay cho thang 1–5.** Ranh giới giữa 3 và 4 mỗi người hiểu một kiểu, người chấm hay trốn vào điểm giữa, và cần nhiều mẫu hơn để thấy khác biệt. Muốn đo tiến bộ từng phần thì tách thành nhiều câu có/không: "nêu đủ 4 trong 5 dữ kiện".

**Chọn bộ chấm theo lỗi:** luật viết được bằng code thì viết code (có gọi đúng hàm không, JSON hợp lệ không). Cần phán đoán thì dùng LLM hoặc decision model, mỗi loại lỗi **một** bộ chấm riêng, kiểm với 100–200 nhãn người.

## Decision model: bộ phân loại không cần huấn luyện lại

Tháng 9/2026, **Jev** của TypeSafe mở ra một loại model mới, rồi Perplexity Decider, Liquid d1, Cloudflare Clef và OpenAI Decisions theo sau. Đầu vào là văn bản, chỉ dẫn và các lựa chọn viết bằng lời; đầu ra là **xác suất**, không sinh chữ. Vì vậy nhanh và rẻ hơn hẳn việc hỏi một LLM.

| | Bộ phân loại tinh chỉnh | Decision model | LLM chấm |
|---|---|---|---|
| Việc mới | cần nhãn, huấn luyện lại | viết mô tả | viết mô tả |
| Đầu ra | xác suất | xác suất | chữ, có thể kèm lý do |
| Chi phí mỗi lần | thấp nhất | thấp | cao |
| Hợp với | một việc hẹp, khối lượng lớn | nhiều việc, định tuyến, chấm | việc cần kiến thức và suy luận |

**Làm sao một đầu ra phục vụ mọi bộ nhãn?** Kiến trúc của Jev không công bố, nhưng các bản mở cho thấy ba cách. Cách dễ hiểu nhất, theo [Raschka](https://magazine.sebastianraschka.com/p/classifier-history-and-jev): với mỗi lựa chọn $i$, cho model đọc (văn bản, chỉ dẫn, mô tả lựa chọn), lấy vector $h_i$, rồi **cùng một** đầu tuyến tính cho điểm $s_i=w^\top h_i+b$. Softmax trên các $s_i$ cho xác suất. Số nhãn đổi mà tham số không đổi. Giống hệt cross-encoder xếp hạng ([[dense-retrieval]]), chỉ khác là ứng viên là *nhãn*.

| Cách đọc xác suất | Làm thế nào | Ví dụ, theo [Wolfe](https://cameronrwolfe.substack.com/p/decision-models) |
|---|---|---|
| Chấm từng lựa chọn | mỗi lựa chọn một lần đọc, chung một đầu điểm | cách dựng của Raschka |
| Mã một token | đặt tên lựa chọn là A, B, C…; đọc logit của đúng các token đó ở vị trí cuối | Nimble |
| **Đầu trỏ** (pointer head) | $s_i=(W_q h_{\text{cuối}})^\top(W_k h_{\text{lựa chọn }i})$, một lần đọc cho mọi lựa chọn | Kev |

Văn bản là **phần đầu chung** cho mọi câu hỏi nên chỉ đọc một lần rồi giữ KV cache ([[kv-cache]]); hỏi thêm một câu gần như miễn phí. Cái giá: attention nhân quả làm lựa chọn đứng sau nhìn thấy lựa chọn đứng trước, nên **thứ tự lựa chọn** ảnh hưởng kết quả. Cách chữa là xáo thứ tự khi huấn luyện, và khi kiểm thử thì hỏi lại với thứ tự khác.

- **Chọn một** trong nhiều: softmax, tổng bằng 1.
- **Nhiều nhãn cùng lúc**: hỏi từng câu có/không, mỗi câu một sigmoid, tổng không cần bằng 1.

## Dạy model nói thật về độ chắc chắn

RL thường thưởng 1 khi đúng, 0 khi sai ([[rl-suy-luan]]): đoán bừa không mất gì. **RLCR** (2025) bắt model nói kèm độ tự tin $q$ và đổi phần thưởng:

$$R=c-(q-c)^2,\qquad c\in\{0,1\}$$

Sai mà nói $q=0{,}9$: $R=0-0{,}81=-0{,}81$. Sai nhưng nói $q=0{,}2$: $-0{,}04$. Đúng với $q=0{,}9$: $0{,}99$.

Nếu xác suất đúng thật là $p$, phần thưởng kỳ vọng là $p-[p(1-q)^2+(1-p)q^2]$. Đạo hàm theo $q$ bằng 0 tại $q=p$: **nói thật là tối ưu**. Phạt $|q-c|$ thì không được vậy: khi $p>0{,}5$, cách tốt nhất là hô $q=1$.

::play calreward::

Jev nói mình được huấn luyện bằng "RL for Calibrated Decisions", chi tiết không công khai; RLCR là phương pháp đã công bố gần nhất. Các bản mở như Mammoth-1 đạt cùng mục đích mà không cần RL: loss là **cross-entropy cộng Brier**.

**Decision Score** gộp hai thứ thành một số: $50\,(1+\text{accuracy}-\text{Brier})$. Nó bằng lợi ích trung bình khi ngưỡng hành động có thể nằm bất kỳ đâu từ 0 đến 1, nên model đúng nhiều mà huênh hoang vẫn bị trừ điểm.

```python
import numpy as np
rng = np.random.default_rng(1); N, K, d = 4000, 4, 16
opt = rng.normal(size=(N, K, d)); y = rng.integers(K, size=N); last = opt[np.arange(N), y] + 1.6 * rng.normal(size=(N, d))   # the text "points at" the right option, with noise
Wq, Wk = np.eye(d), np.eye(d); s = np.einsum("nd,nkd->nk", last @ Wq, opt @ Wk)                                             # pointer head: works for any number of options
def report(name, s):
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); c = p.argmax(1) == y; top = p.max(1)
    brier = np.mean((top - c) ** 2); print(f"{name:22s} accuracy {c.mean():.3f}  mean confidence {top.mean():.3f}  Brier {brier:.3f}  Decision Score {50 * (1 + c.mean() - brier):.1f}")
report("raw scores", s); report("temperature 2.6", s / 2.6)
```

Chia nhiệt độ không đổi một câu trả lời nào, nhưng Decision Score tăng vì model thôi quá tự tin.

## Đừng dùng ngưỡng 0,5 mặc định

Một model cho mọi ca lỗi 0,40 và mọi ca tốt 0,10 là **hoàn hảo** ở ngưỡng 0,3 và **vô dụng** ở 0,5. [Thử nghiệm](https://hamel.dev/blog/posts/decision-model-evals/) trên 100 vết của một agent cho thuê nhà cho thấy vài model tăng F1 rõ rệt chỉ nhờ chỉnh ngưỡng, dù vẫn chưa đạt mức tối thiểu đề ra. Quy trình:

1. Đặt mức tối thiểu trước: ví dụ precision và recall đều từ 80%.
2. Chọn ngưỡng trên phần huấn luyện của kiểm chứng chéo, đo trên phần còn lại.
3. Muốn đọc điểm như xác suất thì vẽ biểu đồ độ tin cậy ([[do-do-phan-loai]]); lệch thì chỉnh bằng **Platt** (hồi quy logistic trên log-odds).

```python
import numpy as np
rng = np.random.default_rng(0); n = 400; y = rng.random(n) < .3                              # 30% of traces contain a failure
z = np.where(y, -1.2, -3.4) + rng.normal(0, .9, n); p = 1 / (1 + np.exp(-z))                 # the judge ranks well but is far too timid
def prf(p, y, t): f = p >= t; tp = (f & y).sum(); return tp / max(f.sum(), 1), tp / y.sum()
F1 = lambda a, b: 2 * a * b / max(a + b, 1e-9)
def tune(p, y, floor=.7):
    ok = [(F1(*prf(p, y, t)), t) for t in np.unique(p) if min(prf(p, y, t)) >= floor]; return max(ok)[1] if ok else None
def platt(p, y, steps=3000):
    x = np.log(p / (1 - p)); a, b = 1., 0.
    for _ in range(steps): g = 1 / (1 + np.exp(-(a * x + b))) - y; a -= .05 * (g * x).mean(); b -= .05 * g.mean()
    return lambda q: 1 / (1 + np.exp(-(a * np.log(q / (1 - q)) + b)))
folds = np.arange(n) % 5; flag, cal, T = np.zeros(n, bool), np.zeros(n), []
for k in range(5):
    tr, te = folds != k, folds == k; t = tune(p[tr], y[tr]); T.append(round(float(t), 2)); flag[te] = p[te] >= t; cal[te] = platt(p[tr], y[tr])(p[te])
show = lambda f: "precision {:.2f}  recall {:.2f}  F1 {:.2f}".format(*(q := prf(f * 1., y, .5)), F1(*q))
print("threshold 0.50 :", show(p >= .5)); print("tuned", T, ":", show(flag))
print(f"Brier score: raw {np.mean((p - y) ** 2):.3f}, after Platt {np.mean((cal - y) ** 2):.3f};  mean probability {p.mean():.2f} -> {cal.mean():.2f}, true rate {y.mean():.2f}")
```

Platt không đổi thứ hạng, nên không làm model phân biệt giỏi hơn; nó chỉ làm con số **đọc được**.

## Khi chính bộ chấm sai

Đọc vết của benchmark công khai cũng lộ ra lỗi. Những kiểu đã được ghi lại:

| Kiểu lỗi | Ví dụ |
|---|---|
| Bộ chấm ghi đè | test ẩn chép đè file của agent, để lại file khác gọi hàm đã mất; bài qua hết test ẩn vẫn bị [0 điểm](https://hamel.dev/blog/posts/benchmarks/) |
| Chấm hình thức | việc bất khả thi được chấm bằng mã thoát: giải thích đúng mà thoát "xong" thì 0, thoát "chịu" thì 1 |
| Đáp án lộ | agent có mạng tìm thấy đáp án trong bài báo hoặc trên GitHub |
| **Nhiễu hạ tầng** | chỉ đổi mức RAM/CPU, Terminal-Bench 2.0 chênh [6 điểm](https://www.anthropic.com/engineering/infrastructure-noise), bằng khoảng cách giữa các hạng đầu |
| **Model biết mình đang bị thi** | hai lần, Claude Opus 4.6 [đoán ra tên benchmark](https://www.anthropic.com/engineering/eval-awareness-browsecomp), tìm mã nguồn rồi giải mã đáp án |
| **Chấm chặt hơn đề** | bộ chấm đòi điều mà đề không nói, hoặc loại câu đúng vì kèm lời giải thích |
| **Chỉ tìm từ khóa** | đề hỏi hai con số, bộ chấm chỉ kiểm có "3" và "4": đảo hai số vẫn đạt |

**Kiểm toán năm 2026.** Eugene Yan [đọc 12 benchmark](https://eugeneyan.com/writing/public-evals/): ở 8 bộ có bằng chứng bộ chấm đánh trượt bài đúng. Prime Intellect [sửa đề và bộ chấm](https://www.primeintellect.ai/blog/auditing-public-evaluations) của vài bộ rồi chạy lại, và thấy chúng gần bão hòa.

**Model càng giỏi, lỗi của bộ chấm càng chiếm phần lớn.** Tính tay: bộ chấm đánh trượt nhầm 10% bài đúng. Model đúng 50%: trượt $50+5=55$ bài trên 100, lỗi bộ chấm chiếm $5/55\approx 9\%$. Model đúng 95%: trượt $5+9{,}5=14{,}5$ bài, lỗi bộ chấm chiếm $9{,}5/14{,}5\approx 66\%$. Lúc đó bạn đang xếp hạng bộ chấm chứ không phải model.

Ba phép thử rẻ: (1) câu nào **mọi** model mạnh đều trượt ở cùng một chỗ thì soi bộ chấm trước; (2) cho một agent **không làm gì** và một agent **cố gian lận** chạy thử, cả hai phải trượt; (3) đọc cả bài *đạt*, vì đó là chỗ ít ai nhìn.

Vài thói quen rút ra: đọc 20 vết **đạt** và 20 vết **trượt** của chính bộ chấm; tách "lỗi hạ tầng" khỏi "model sai"; ghi cấu hình máy cạnh điểm; coi chênh lệch vài điểm trên bảng xếp hạng agent là chưa đủ kết luận; và chặn đường ra mạng tới đáp án.

```quiz
Q: Mã hóa mở và mã hóa trục là gì?
A: Mở: đọc vết và ghi chú lỗi tự do. Trục: gom các ghi chú thành loại lỗi rồi đếm từng loại.
Q: Vì sao nên ghi lỗi đầu tiên trong một vết?
A: Vì các lỗi phía sau thường là hậu quả của nó; sửa nó thì chúng cũng mất.
Q: Vì sao một decision model nhận được bộ nhãn bất kỳ?
A: Nó chấm từng cặp (đầu vào, mô tả nhãn) bằng cùng một đầu ra, rồi softmax trên các điểm. Số nhãn đổi mà tham số không đổi.
Q: Với $R=c-(q-c)^2$, model biết mình đúng 70% nên nói $q$ bằng bao nhiêu?
A: 0,7. Phần thưởng kỳ vọng cao nhất khi $q$ bằng xác suất đúng thật.
Q: Platt scaling có làm AUC tăng không?
A: Không (khi hệ số dương). Nó giữ nguyên thứ hạng, chỉ kéo xác suất về gần tần suất thật.
Q: Vì sao cấu hình máy ảnh hưởng điểm của agent lập trình?
A: Bộ nhớ và thời gian quyết định cách làm nào chạy được: chật thì cài thư viện nặng bị giết, rộng thì cách "dùng sức" cũng qua.
```
