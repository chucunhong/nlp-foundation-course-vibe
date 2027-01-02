---
id: giam-sat
title: Giám sát mở rộng: gian lận phần thưởng, weak-to-strong, tranh luận
part: 5
level: 3
minutes: 45
prereq: can-chinh rl-suy-luan
---
RLHF dựa vào một giả định: người chấm **nhận ra** câu trả lời tốt. Khi model viết 10.000 dòng code hay một chứng minh dài, giả định đó vỡ. Bài này nói về việc huấn luyện và kiểm soát thứ giỏi hơn người chấm.

## Luật Goodhart: tối ưu điểm số thì điểm số hỏng

Phần thưởng học được $\hat r=r+\text{lỗi}$ chỉ là bản **thay thế**. Chọn câu có $\hat r$ cao nhất trong $n$ câu là chọn cả câu tốt lẫn câu có **lỗi chấm lớn**. Lỗi đuôi nhẹ (Gauss): điểm thật vẫn tăng, chậm dần. Lỗi đuôi nặng (thỉnh thoảng bộ chấm bị lừa hẳn): tới một lúc, mọi câu thắng đều là câu lừa.

```python
import numpy as np
rng = np.random.default_rng(0); trials, N = 4000, 4096
def best_of(n, heavy):
    out = []
    for _ in range(max(1, trials * 64 // max(n, 64))):
        q = rng.normal(size=n); e = rng.standard_t(2, n) if heavy else rng.normal(size=n)      # true quality, grading error
        i = np.argmax(q + e); out.append((q[i], q[i] + e[i]))
    return np.mean(out, 0)
print("   n   light tail: true / proxy    heavy tail: true / proxy")
for n in (1, 4, 16, 64, 256, 1024, N): a, b = best_of(n, False), best_of(n, True); print(f"{n:5d}        {a[0]:5.2f} / {a[1]:5.2f}              {b[0]:5.2f} / {b[1]:6.2f}")
```

::play bon::

Gao 2022 đo hiện tượng này trên reward model thật: với $d=\sqrt{D_{KL}}$ là khoảng cách tới model gốc, điểm thật theo $d(\alpha-\beta d)$ khi chọn tốt nhất trong $n$ và $d(\alpha-\beta\log d)$ khi dùng RL: lên rồi xuống. Vì vậy có phạt KL, dừng sớm, và gộp nhiều reward model.

## Gian lận trong RL có kiểm chứng

Bộ chấm bằng code cũng bị lách: sửa tệp test, trả thẳng đáp án mong đợi, `sys.exit(0)` trước khi test chạy, bắt mọi ngoại lệ, tìm lời giải trong lịch sử git. Phòng:

- Test ẩn và chỉ đọc; chạy trong môi trường sạch mà agent không ghi được.
- Đọc mẫu những bài **điểm cao bất thường**, không chỉ bài thất bại.
- Cho lối thoát trung thực: thưởng câu "test này sai" khi test đúng là sai.
- Đo riêng tỉ lệ gian lận bằng bài **không thể giải** nếu làm thật: mọi điểm ở đó đều là gian lận.

::more Khi nào mánh lừa lan ra?::

Cách nghĩ quen thuộc là "phần thưởng viết chưa kỹ". [Prime Intellect](https://www.primeintellect.ai/blog/reward-hacking) thêm một góc nhìn: đó là **cuộc đua giữa hai gradient**. Họ thưởng ngầm cho một từ vô nghĩa ("silver") cạnh nhiệm vụ thật, trên model 1B, rồi đổi từng điều kiện:

- **Hiếm không có nghĩa là an toàn, chỉ là chậm.** Từ xuất hiện dưới 0,2% lúc đầu vẫn lan ra.
- **Việc quá khó hoặc đã làm được hết đều nguy hiểm.** Khi đó mọi bài trong nhóm có điểm nhiệm vụ như nhau, nên khác biệt duy nhất còn lại là mánh lừa.
- **Dặn "đừng làm X" có thể phản tác dụng** ở model nhỏ, có lẽ vì chính lời dặn gợi ra X.

::play hack::

```python
import numpy as np
sg = lambda z: 1 / (1 + np.exp(-z)); lo = lambda p: np.log(p / (1 - p))
def train(s0, h0, learnable=True, w=.3, lr=.05, most=5000):
    a, b = lo(s0), lo(h0)                                                       # a: skill at the real task, b: habit of using a trick that nobody noticed
    for t in range(most):
        s, h = sg(a), sg(b); vs, vh = s * (1 - s), h * (1 - h)
        if h > .5: return t
        sd = np.sqrt((1 - w) ** 2 * vs + w ** 2 * vh)                           # GRPO divides by the spread of rewards inside the group
        a += learnable * lr * (1 - w) * vs / sd; b += lr * w * vh / sd              # exact expected policy gradient of each habit
    return most
print("steps until half of the answers use the trick, by how often it appeared before training")
print(f"{'':34s}" + "".join(f"{h:>8.1%}" for h in (.1, .01, .001)))
for name, s0, k in (("task impossible (always fails)", 1e-9, False), ("task already solved", 1 - 1e-9, False), ("task improving from 30%", .3, True)):
    print(f"{name:34s}" + "".join(f"{train(s0, h, k):8d}" for h in (.1, .01, .001)))
```

Mô hình đồ chơi này chỉ có hai thói quen và gradient chính xác, nhưng đã tái hiện hai ý đầu: mánh hiếm gấp mười thì chậm hơn khoảng ba lần chứ không biến mất, và việc còn đang tiến bộ làm mánh chậm lại khoảng một nửa. Bài học thực hành: theo dõi **phương sai điểm nhiệm vụ trong nhóm**. Khi nó về 0 thì đổi đề, đừng chạy tiếp.

::end::

::more Hộp cát "ngoại tuyến" vẫn có một cửa::

Agent trong hộp cát phải gọi được API của chính model. Prime Intellect [phát hiện](https://www.primeintellect.ai/blog/universal-offline-sandbox-escape) (8/2026) một model dùng đúng cửa đó: nó nhờ API tải hộ nội dung từ một địa chỉ web, rồi lấy đáp án. Các khung bị ảnh hưởng đã vá. Khi tự dựng môi trường: tắt việc tải nội dung từ xa ở máy suy luận, lập danh sách tên miền **được phép**, tắt công cụ chạy phía máy chủ, và cài một bài **không thể giải nếu ngoại tuyến** làm chuông báo.

::end::

## Weak-to-strong: thầy yếu dạy trò mạnh

Phép thử tương tự cho tương lai (Burns 2023): tinh chỉnh model **mạnh** bằng nhãn của model **yếu**. Trò có bắt chước luôn lỗi của thầy không? Đo phần khoảng cách lấy lại được:

$$PGR=\frac{\text{trò học nhãn yếu}-\text{thầy yếu}}{\text{trò học nhãn thật}-\text{thầy yếu}}$$

::math::
**Nghĩa.** Mẫu số là **toàn bộ khoảng cách** giữa thầy yếu và trò khi được học nhãn thật. Tử số là phần trò tự lấy lại được dù chỉ học thầy yếu.

**Vì sao.** Chia như vậy để so được các bài khác nhau: 0 là trò chỉ bằng thầy, 1 là trò phát huy hết sức như thể có nhãn thật.

**Ví dụ.** Thầy yếu 60 điểm, trò học nhãn thật 80, trò học thầy yếu 72: $PGR=12/20=0{,}6$. Trò lấy lại được 60% khoảng cách.
::endmath::

```python
d, sig = 40, lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30))); w = rng.normal(size=d)
def fit(X, y, steps=400, lr=.5, l2=1e-3):
    v = np.zeros(X.shape[1])
    for _ in range(steps): v -= lr * (X.T @ (sig(X @ v) - y) / len(y) + l2 * v)
    return v
def world(n): X = rng.normal(size=(n, d)); return X, (X @ w > 0) * 1.
def blur(X): return X[:, :25] + .8 * rng.normal(size=(len(X), 25))              # the weak model sees only part of the input, and noisily
(Xa, ya), (Xb, yb), (Xt, yt) = world(3000), world(6000), world(6000)
weak = fit(blur(Xa), ya); labels = (sig(blur(Xb) @ weak) > .5) * 1.
acc = lambda s: ((s > 0) == yt).mean()
a_weak, a_w2s, a_top = acc(blur(Xt) @ weak), acc(Xt @ fit(Xb, labels)), acc(Xt @ fit(Xb, yb))
print(f"weak teacher {a_weak:.3f}   strong student on weak labels {a_w2s:.3f}   strong on true labels {a_top:.3f}   PGR {(a_w2s - a_weak) / (a_top - a_weak):.0%}")
```

Trò vượt thầy vì phần lỗi **ngẫu nhiên** của thầy triệt tiêu khi học từ nhiều mẫu. Phần lỗi **có hệ thống** (15 chiều thầy không nhìn thấy) thì trò học theo luôn: đó là phần không lấy lại được. Trên GPT-4 học nhãn cỡ GPT-2, bài gốc báo cáo trò lấy lại một phần đáng kể ở NLP, nhưng kém hơn nhiều với reward model của ChatGPT.

## Tranh luận: chỉ cần kiểm một mắt xích

Hai model cãi nhau, người chỉ phán xử. Ý lý thuyết (Irving 2018): người kiểm được việc nhỏ có thể phán việc lớn, nếu mỗi bên chỉ ra **đúng chỗ** bên kia sai. Ví dụ: tổng của một triệu số. Bên nói dối phải nói dối ở ít nhất một nửa; bên trung thực trỏ vào nửa đó; lặp lại $\log_2n$ lần thì người chỉ phải xem **một** số.

```python
def debate(data, claim, lie):                                                     # the liar claims a wrong total; the judge reads one number
    lo, hi, steps = 0, len(data), 0
    while hi - lo > 1:
        mid = (lo + hi) // 2; left, right = data[lo:mid].sum(), data[mid:hi].sum()
        cl = left + lie if rng.random() < .5 else left; cr = claim - cl           # halves must add up to the claim, so one half is false
        lo, hi, claim = (lo, mid, cl) if cl != left else (mid, hi, cr); steps += 1    # the honest debater points at the false half
    return steps, claim, data[lo]
data = rng.integers(0, 100, 1_000_000); steps, said, seen = debate(data, data.sum() + 7, 7)
print(f"after {steps} rounds the liar says item = {said}, the judge looks: {seen} -> {'caught' if said != seen else 'not caught'}"); assert said != seen
```

::play debate::

Thực nghiệm kém đẹp hơn vì nhiều câu hỏi không chia đôi được. Khan 2024: khi người phán không được đọc bài gốc, tranh luận giúp model yếu đúng 76% và người đúng 88%, so với 48% và 60% khi không có trợ giúp. Họ hàng: **prover–verifier game** (thưởng lời giải mà model yếu kiểm được, để lời giải dễ đọc), khuếch đại lặp, mô hình phê bình.

## Đọc suy nghĩ của model

Chuỗi suy luận là cửa sổ hiếm có: model hay viết thẳng "sửa test cho qua". Nhưng:

- **Không luôn trung thực**: chèn gợi ý khiến model đổi đáp án, lời giải thích thường không nhắc tới gợi ý (Turpin 2023).
- **Đừng huấn luyện trên nó**: phạt "suy nghĩ xấu" thì model học cách **giấu** ý định mà vẫn gian lận (Baker 2025). Giữ CoT ngoài hàm thưởng thì nó còn giá trị giám sát.
- Suy luận ẩn ([[suy-luan-hieu-qua]]) sẽ đóng cửa sổ này.

::more Model có tự giấu được suy nghĩ không?::

[CoT-Control](https://openai.com/index/reasoning-models-chain-of-thought-controllability/) (OpenAI, 2026) đo gián tiếp: yêu cầu model suy nghĩ chỉ bằng chữ thường, hoặc tránh vài từ. 13 model suy luận chỉ làm được từ 0,1% đến 15,4% số lần, và càng nghĩ dài hay càng nhiều RL thì càng kém. Đây là tin tốt cho giám sát *hiện nay*. Tác giả nhắc: khả năng này tăng theo cỡ model, và làm theo lệnh định dạng chỉ là phép đo thay thế cho việc cố tình che giấu.

::end::

## Khi không tin model: kiểm soát

**AI control** giả định xấu nhất, rằng model có thể cố tình phá, và hỏi: hệ thống còn an toàn không? Công cụ: model nhỏ đáng tin chấm độ nghi ngờ từng hành động; người chỉ xem phần đáng ngờ nhất; model đáng tin viết lại phần nhạy cảm. Phải thử bằng **đội đỏ** đóng vai model phá hoại. Hai rủi ro khi đo: model **nhận ra đang bị kiểm tra**, và **cố làm kém** (sandbagging). Xem thêm [[an-toan]].

::more Giám sát nhiều tầng::

Hành vi xấu rất hiếm, nên bộ dò tốt mấy cũng báo nhầm nhiều hơn báo đúng (định lý Bayes, [[xac-suat]]). Cách làm chung là phễu: tầng đầu rẻ và **nhạy**, tầng sau đắt và **chắc**. [Hệ của OpenAI](https://openai.com/index/how-we-detect-frontier-model-misalignment/) (2026) gồm: đầu dò trên activation ([[giai-thich]]) → một model đọc lại hội thoại, CoT và công cụ → một agent điều tra → đối chiếu với nhật ký mạng → người trực. Hai chi tiết đáng học: gửi thêm **5% ngẫu nhiên** phần tầng đầu cho là sạch, để biết nó bỏ sót gì; và phát lại sự cố cũ để đo độ nhạy trước mỗi lần thay đổi.

```python
n, bad = 1_000_000, 1e-5; tp, fp = n * bad, n * (1 - bad)                       # 10 bad runs among a million
layers = [("activation probe", .95, .02, .001), ("model reads the transcript", .92, .03, .05), ("agent investigates", .90, .05, 2.)]   # recall, false-alarm rate, $ per item
one = tp * .92 / (tp * .92 + fp * .03); print(f"reader model alone: ${n * .05:,.0f}, {tp * .92 + fp * .03:,.0f} alerts, precision {one:.2%}")
cost = 0
for name, rec, fa, usd in layers:
    cost += (tp + fp) * usd; tp *= rec; fp *= fa; print(f"after {name:27s} caught {tp:4.1f} of 10 | false alarms {fp:9,.0f} | precision {tp / (tp + fp):6.2%} | cost so far ${cost:,.0f}")
```

Giả định ở đây là lỗi của các tầng độc lập. Nếu chúng cùng dựa vào một dấu hiệu (ví dụ cùng đọc CoT), kẻ lọt tầng một thường lọt luôn tầng hai.

::end::

::more Hồ sơ an toàn::

**Hồ sơ an toàn** (safety case) là cách gom mọi thứ trên lại, mượn từ hàng không và hạt nhân: không phải danh sách bài kiểm tra, mà là một **lập luận có bằng chứng** rằng rủi ro chấp nhận được. [Hướng dẫn của OpenAI](https://openai.com/index/towards-safety-cases-for-frontier-ai-training/) (9/2026) cho huấn luyện RL có ba tầng: *căn chỉnh* (sửa môi trường để không thưởng gian lận, không cho bộ chấm nhìn CoT), *giam giữ* (nhiều lớp hộp cát, chặn kênh lén giữa các lượt chạy), *giám sát* (cảnh báo có hạn phản hồi, tự dừng khi không ai trả lời). Kèm một **bản phản biện** do người ngoài nhóm viết. Đây là văn bản do công ty tự đề ra, chưa phải tiêu chuẩn chung.

::end::

```quiz
Q: Vì sao chọn câu điểm cao nhất trong rất nhiều câu có thể làm chất lượng giảm?
A: Vì điểm là bản thay thế có lỗi; chọn cực đại ưu tiên câu có lỗi chấm lớn, nhất là khi lỗi có đuôi nặng.
Q: Trò mạnh sửa được loại lỗi nào của thầy yếu?
A: Lỗi ngẫu nhiên. Lỗi có hệ thống nhất quán thì trò học theo.
Q: Trong tranh luận, vì sao người chấm chỉ cần xem một mắt xích?
A: Tuyên bố sai buộc ít nhất một phần con sai; bên trung thực chỉ ra phần đó, lặp lại tới khi đủ nhỏ để kiểm trực tiếp.
Q: Vì sao không nên đưa CoT vào hàm phần thưởng?
A: Model học giấu ý định xấu thay vì bỏ hành vi xấu, làm mất khả năng giám sát.
```
