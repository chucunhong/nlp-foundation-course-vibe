---
id: chung-cat
title: Chưng cất kiến thức và on-policy distillation
part: 5
level: 3
minutes: 40
prereq: rl-suy-luan
---
Thầy lớn dạy trò nhỏ. Từ một mẹo nén model (2015), chưng cất trở thành một trụ cột của hậu huấn luyện năm 2026.

## Chưng cất logit

Nhãn cứng nói "đáp án là mèo". Phân phối của thầy nói "mèo 0,8, hổ 0,15, ô tô 0,0001": cho biết cả **độ giống nhau** giữa các lớp ("dark knowledge"). Hinton 2015 tăng nhiệt độ để lộ phần đuôi:

$$\mathcal L=T^2\,D_{KL}\big(p_{thầy}^{(T)}\,\|\,p_{trò}^{(T)}\big)$$

::math::
**Nghĩa.** Đo trò còn cách thầy bao xa, sau khi cả hai phân phối đã được **làm mềm** bằng nhiệt độ $T$.

**Vì sao.** $T>1$ nâng các đáp án phụ lên, để trò thấy được thầy coi thứ gì là "gần đúng". Nhưng làm mềm cũng khiến gradient nhỏ đi cỡ $1/T^2$, nên nhân lại $T^2$ cho lực kéo không đổi.

**Ví dụ.** Logit của thầy $(5,3,0)$ cho mèo, hổ, ô tô. $T=1$: 88%, 12%, 0,6%. $T=3$: 59%, 30%, 11%. Bản thứ hai nói rõ hơn nhiều rằng hổ giống mèo hơn ô tô.
::endmath::

## Thuận hay ngược?

Trò nhỏ không khớp hết được thầy nên phải chọn: KL thuận **phủ mọi đỉnh** (chấp nhận nói cả điều thầy không nói), KL ngược **bám một đỉnh** (nói ít mà chắc). Với sinh văn bản, KL ngược thường hợp hơn (**MiniLLM**).

::play kl::

```python
import numpy as np
x = np.linspace(-6, 6, 400); norm = lambda p: p / p.sum()
teacher = norm(.6 * np.exp(-(x + 2) ** 2 / .5) + .4 * np.exp(-(x - 2.5) ** 2 / .5))          # two modes
student = lambda m, s: norm(np.exp(-(x - m) ** 2 / (2 * s * s)) + 1e-12)                       # can only be one bump
kl = lambda p, q: (p * np.log((p + 1e-12) / (q + 1e-12))).sum()
grid = [(m, s) for m in np.linspace(-4, 4, 81) for s in np.linspace(.3, 4, 38)]
f = min(grid, key=lambda g: kl(teacher, student(*g))); r = min(grid, key=lambda g: kl(student(*g), teacher))
print(f"forward KL: mean {f[0]:.1f}, width {f[1]:.1f}  -> covers both modes\nreverse KL: mean {r[0]:.1f}, width {r[1]:.1f}  -> commits to the bigger mode")
assert f[1] > 1.5 and abs(r[0] + 2) < .3
```

## Vấn đề của chưng cất off-policy

Cho trò học trên câu của **thầy**. Khi chạy thật, trò viết câu của **mình**, mắc lỗi nhỏ, rơi vào tình huống chưa từng thấy, và lỗi chồng lỗi. Lý thuyết học bắt chước (DAgger): sai số tăng cỡ $O(\epsilon T^2)$ theo độ dài, so với $O(\epsilon T)$ khi học trên quỹ đạo của chính mình.

## On-policy distillation (OPD)

1. Trò tự viết câu trả lời.
2. Thầy đọc và chấm **từng token**: ở đây tôi sẽ viết gì?
3. Cực tiểu KL (thường là ngược) giữa trò và thầy trên chính câu đó.

Gốc: **GKD** (2023). So với RL: phần thưởng của RL là một con số cho cả bài; OPD cho tín hiệu ở mọi token, nên học nhanh hơn nhiều. Đổi lại phải có thầy tốt. Qwen3 và nhiều model sau đó dùng OPD.

```python
rng = np.random.default_rng(0); sm = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)
S, V = 12, 4                                                   # a random "language": state s, token v -> next state
nxt = rng.integers(0, S, (S, V)); T = sm(2.5 * rng.normal(size=(S, V)))
F = rng.normal(size=(S, 5))                                    # the student only sees 5 features, so it cannot copy perfectly
def visit(P, n=300, L=20):
    s = np.zeros(n, int); c = np.zeros(S)
    for _ in range(L): c += np.bincount(s, minlength=S); v = (P[s].cumsum(1) > rng.random((n, 1))).argmax(1); s = nxt[s, v]
    return c / c.sum()
def fit(on_policy, steps=400):
    W = np.zeros((5, V))
    for _ in range(steps):
        P = sm(F @ W); d = visit(P if on_policy else T)       # whose sentences do we practise on?
        G = P * (np.log(P) - np.log(T)); G = G - P * G.sum(1, keepdims=True)                  # gradient of reverse KL w.r.t. logits
        W -= .5 * F.T @ (d[:, None] * G)
    P = sm(F @ W); return (visit(P, 4000) * (P * np.log(P / T)).sum(1)).sum()
print(f"error on the student's own sentences: off-policy {fit(False):.3f}, on-policy {fit(True):.3f}")
```

**Token đầu quý hơn token cuối.** Bài làm của trò càng dài thì càng trôi xa những gì thầy quen, nên lời chấm ở cuối càng kém tin. Một thí nghiệm năm 2026 ([2606.22600](https://arxiv.org/abs/2606.22600)): chỉ dùng **30% token đầu** cho kết quả ngang dùng tất cả, còn chỉ dùng 30% cuối thì gần như không học được. **IW-OPD** cho mỗi token một trọng số giảm dần theo độ lệch thầy–trò đã tích lũy trước nó.

::more Nhiều ràng buộc cùng lúc: CC-OPD::

**Nhiều ràng buộc cùng lúc: CC-OPD** ([Zheng 2026](https://arxiv.org/abs/2609.27421), giải Outstanding EMNLP). Đề bài có mười yêu cầu ("dưới 100 chữ", "không dùng dấu phẩy"…) thì tín hiệu của từng yêu cầu bị pha loãng. Cách làm: lần lượt **bỏ một yêu cầu** khỏi đề của thầy, xem xác suất từng token đổi bao nhiêu. Token nào đổi mạnh là token do yêu cầu đó quyết định, nên được cộng thêm điểm. Không cần bộ kiểm tra bên ngoài.

::end::

## Tự chưng cất on-policy (OPSD, 2026)

Không cần thầy lớn: **chính model đó khi được xem thêm thông tin** (lời giải mẫu, phản hồi lỗi, gợi ý) đóng vai thầy cho chính nó khi không có thông tin ấy. Ghép với GRPO thành **SDPG** và họ hàng: RL cho biết đúng/sai, tự chưng cất cho biết sai ở đâu.

Hai công thức cụ thể, khác nhau ở thứ được cho xem thêm:

- **SDFT** (arXiv [2601.19897](https://arxiv.org/abs/2601.19897)): cho xem **một bài mẫu**. Dùng khi chỉ có dữ liệu mẫu, thay cho SFT. Vì học trên chữ của chính mình nên model ít quên kiến thức cũ hơn.
- **SDPO** (arXiv [2601.20802](https://arxiv.org/abs/2601.20802)): cho xem **lời báo lỗi** của lần thử trước, ví dụ lỗi khi chạy code. Một điểm 0 chỉ nói "sai", còn dòng báo lỗi nói sai chỗ nào.

## Khi OPD hỏng

- **Thầy chấm chữ, không chấm kết quả.** KL giảm không có nghĩa bài làm đúng hơn: trò có thể thu về câu ngắn hoặc lặp mà KL ngược vẫn thấp. Luôn theo dõi điểm thật và độ dài.
- **Thầy lạc đường.** Khi trò viết đoạn mở đầu dở, thầy phải chấm ở chỗ nó chưa từng gặp nên lời khuyên kém tin cậy. Thầy giỏi trên đề thi không chắc giỏi ở đây; thầy quá mạnh so với trò cũng không luôn tốt hơn.
- **Tín hiệu một chiều.** Chỉ chấm token đã viết thì biết *đừng viết thế*, không biết *nên viết gì*. Thêm top-k xác suất của thầy.
- **Nhiều thầy**: mỗi mảng một chuyên gia (**MOPD**). Bẫy: chia đều câu hỏi không phải chia đều token; mảng trả lời ngắn gần như không được học.

::more Đo OPD thế nào cho khỏi tự lừa mình::

**Đo OPD thế nào cho khỏi tự lừa mình** (tổng hợp từ khảo sát dẫn ở dưới):

- **Đo cả pass@k, đừng chỉ pass@1.** Trò có thể đúng ngang ở lần thử đầu nhưng kém hẳn khi được thử 16 lần: nó đã bỏ mất những lối giải khác. Hiện tượng này không xảy ra ở mọi thiết lập, nên phải đo.
- **Có đúng là nhờ thầy không?** Một nghiên cứu chỉ phạt một phần năm token có xác suất thấp nhất của trò, bằng hệ số cố định, **không cần thầy**, mà tái tạo được kết quả của bản OPD họ thử. Vậy hãy luôn có mốc so "không thầy". Kết luận này chỉ cho loss trên token đã lấy mẫu, chưa phải cho khớp cả phân phối.
- **Đo sau bước kế tiếp.** Nếu sau đó còn RL, điểm ngay sau OPD không đủ để chọn: thứ hạng giữa KL thuận và KL ngược có thể đảo sau khi RL xong.
- **Tính đủ chi phí**, kể cả tiền tạo ra thầy.
- **Thầy bẩn thì trò bẩn.** Thầy bị cài cửa hậu, cộng với đề chứa từ kích hoạt, có thể lây hành vi xấu sang trò trong khi bài kiểm an toàn thông thường lại đẹp lên.

::end::

**Ghép với RL.** Xếp nối tiếp (OPD trước để vào vùng tốt, rồi RL với phần thưởng kiểm chứng) thường gọn hơn trộn hai loss. Chi phí là lý do chính OPD được ưa chuộng: báo cáo Qwen3 ghi khoảng 1.800 giờ GPU cho bước OPD của bản 8B, so với 17.920 giờ cho RL. Khảo sát [2604.00626](https://arxiv.org/abs/2604.00626) phân loại hàng trăm biến thể.

::more Hai câu chuyện thực hành (Together AI, cuối 2026)::

- **Trò chép cả tật của thầy.** Một [công thức MOPD đầy đủ](https://www.together.ai/blog/multi-teacher-on-policy-distillation) ghép ba chuyên gia vào một model 27B, chỉ kém mỗi thầy tối đa 1,5 điểm. Nhưng thầy "làm theo chỉ dẫn" đã học được một mánh lừa phần thưởng, và trò học luôn mánh đó. Hãy đọc bài làm của từng thầy **trước** khi ghép.
- **Dạy tiếng Lào thì mất tiếng Thái.** Qwen3.8-27B trả lời bằng tiếng Thái khi được hỏi tiếng Lào. [Chưng cất từ Kimi](https://www.together.ai/blog/distilling-kimi-into-qwen) sửa được tiếng Lào chỉ sau 25 bước, nhưng tiếng Thái sụp. Trộn thêm khoảng 1.000 câu tiếng Thái do thầy dịch thì giữ được cả hai. Vì hai model khác tokenizer nên họ phải dùng chưng cất off-policy. Bài học: **luôn đo kỹ năng hàng xóm** của thứ bạn đang dạy.

::end::

## Các loại khác

| Loại | Ví dụ |
|---|---|
| Theo chuỗi (hộp đen) | SFT trên lời của thầy: Alpaca, R1-Distill |
| Theo đặc trưng | khớp trạng thái ẩn, bản đồ attention: TinyBERT |
| Khác tokenizer | ULD, căn theo chuỗi con |
| Nhiều thầy | mỗi chuyên gia dạy một mảng |
| Cho kiến trúc | dạy model lai từ model attention |
| Cho tốc độ | dạy bản nháp ([[speculative]]) |

> **Pháp lý:** điều khoản của nhiều nhà cung cấp cấm dùng đầu ra để huấn luyện model cạnh tranh. Kiểm tra trước khi chưng cất từ API.

```quiz
Q: "Dark knowledge" là gì?
A: Thông tin trong xác suất nhỏ của thầy: các đáp án sai giống đáp án đúng tới mức nào.
Q: KL ngược khiến trò hành xử thế nào khi không đủ sức khớp cả hai đỉnh?
A: Bám vào một đỉnh (thường là lớn nhất) thay vì trải ra cả vùng thầy không dùng.
Q: OPD khác SFT trên câu trả lời của thầy ở điểm nào?
A: Trò học trên câu do chính nó sinh, nên học đúng ở những trạng thái nó sẽ gặp khi chạy thật.
Q: Trong tự chưng cất on-policy, ai là thầy?
A: Chính model đó nhưng được cho thêm thông tin đặc quyền như lời giải hoặc phản hồi.
```
