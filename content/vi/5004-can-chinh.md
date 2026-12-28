---
id: can-chinh
title: Căn chỉnh: SFT, RLHF, DPO và các biến thể
part: 5
level: 2
minutes: 55
prereq: ho-model xac-suat
---
Model base chỉ biết viết tiếp. Hỏi "Thủ đô Pháp là gì?" nó có thể viết tiếp thành một danh sách câu hỏi. Căn chỉnh biến nó thành trợ lý.

## Bước 1: SFT

Huấn luyện trên cặp (chỉ dẫn, trả lời) theo **chat template**, chỉ tính loss trên phần trả lời.

- **Dữ liệu ít mà tốt**: LIMA cho thấy 1.000 ví dụ chọn kỹ đã đi rất xa.
- Nguồn: người viết, chưng cất (Alpaca), tự sinh (Self-Instruct), tiến hóa độ khó (Evol-Instruct), Magpie.
- **NEFTune**: thêm nhiễu vào embedding khi SFT.

Hai mốc nên nhớ. **FLAN** (2021): viết lại hơn 60 tác vụ NLP thành chỉ dẫn rồi fine-tune, model làm tốt hơn cả ở tác vụ **chưa từng gặp**. **InstructGPT** (2022): SFT, mô hình phần thưởng, rồi PPO, đúng ba bước của bài này. Người chấm thích bản 1,3 tỷ tham số đã căn chỉnh hơn GPT-3 175 tỷ: căn chỉnh có thể đáng giá hơn phóng to.

## Bước 2: học từ sở thích

Khó viết câu trả lời hoàn hảo, nhưng dễ nói "A hay hơn B". **Mô hình phần thưởng** học từ các cặp so sánh bằng Bradley–Terry:

$$P(y_w\succ y_l)=\sigma(r(y_w)-r(y_l)),\qquad \mathcal L_{RM}=-\log\sigma(r(y_w)-r(y_l))$$

**Tính tay:** $r_w=2,r_l=1$: $P=\sigma(1)=0.73$, loss $0.31$.

## RLHF với PPO

$$\max_\pi\ \mathbb E_{y\sim\pi}[r(y)]-\beta D_{KL}(\pi\|\pi_{ref})$$

Phần KL giữ model gần bản SFT. Thiếu nó, model tìm ra mánh lừa phần thưởng (**reward hacking**): dài dòng, nịnh, định dạng màu mè. PPO cần bốn mạng: policy, reference, reward, value. Hiệu quả nhưng nặng và khó chỉnh.

::play bon::

## DPO: bỏ vòng RL

Rafailov 2023: bài toán trên có nghiệm đóng $\pi^*\propto\pi_{ref}\,e^{r/\beta}$. Đảo lại, $r=\beta\log\frac{\pi}{\pi_{ref}}+\text{hằng số}$. Thế vào Bradley–Terry, hằng số triệt tiêu, còn một loss phân loại:

$$\mathcal L_{DPO}=-\log\sigma\left(\beta\Big[\log\tfrac{\pi(y_w)}{\pi_{ref}(y_w)}-\log\tfrac{\pi(y_l)}{\pi_{ref}(y_l)}\Big]\right)$$

Không cần mô hình phần thưởng hay lấy mẫu.

**Tính tay:** so với reference, log-prob câu thắng tăng 1,0, câu thua giảm 1,0, $\beta=0.1$: bên trong là $0.2$, loss $=-\log\sigma(0.2)=0.598$. Lúc đầu là $\ln2=0.693$.

```python
import numpy as np
rng = np.random.default_rng(0); sig = lambda z: 1 / (1 + np.exp(-z))
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()

# A toy policy choosing among 6 answers. The true reward is hidden; we only see pairwise preferences.
reward = np.array([0., .5, 1., 1.5, 2., 3.]); ref = softmax(np.array([2., 1.5, 1., .5, 0, -1.])); beta = .5
pairs = [(a, b) if rng.random() < sig(reward[a] - reward[b]) else (b, a) for a, b in rng.integers(0, 6, (20000, 2)) if a != b]
w, l = np.array(pairs).T
z = np.log(ref).copy()
for _ in range(3000):
    lp = np.log(softmax(z)) - np.log(ref); m = beta * (lp[w] - lp[l]); g = -(1 - sig(m)) * beta        # dLoss/dmargin
    grad = (np.bincount(w, g, 6) + np.bincount(l, -g, 6)) / len(w); z -= 2 * grad                      # softmax terms cancel in w - l
best = softmax(np.log(ref) + reward / beta)                                                            # closed-form RLHF optimum
print("reference  ", ref.round(3)); print("DPO        ", softmax(z).round(3)); print("closed form", best.round(3))
assert np.abs(softmax(z) - best).max() < .08
```

DPO học từ cặp so sánh và đi tới đúng nghiệm mà RLHF nhắm tới.

## Vườn thú *PO

| Tên | Khác DPO thế nào |
|---|---|
| **IPO** | loss bình phương, tránh tự tin quá mức |
| **KTO** | không cần cặp; chỉ cần nhãn "tốt" hoặc "xấu" từng câu |
| **ORPO** | gộp SFT và sở thích vào một bước, không cần reference |
| **SimPO** | bỏ reference, chuẩn hóa theo độ dài, thêm lề |
| cDPO, rDPO | chịu được nhãn nhiễu |
| R-DPO | trừ thiên lệch độ dài |
| Step-DPO | so sánh từng bước suy luận |
| Online/Iterative DPO, RSO | lấy mẫu mới từ model hiện tại |
| SPIN, Self-rewarding | model tự tạo cặp, tự chấm |
| RRHF, SLiC, CPO | dùng xếp hạng hoặc lề |

**Khi nào dùng gì:** DPO rẻ, ổn định, hợp cho văn phong và độ hữu ích. PPO/GRPO online mạnh hơn khi có phần thưởng tốt, nhất là khi kiểm chứng được ([[rl-suy-luan]]).

## Phản hồi từ AI

**Constitutional AI / RLAIF**: model tự phê bình theo bộ nguyên tắc, AI chấm thay người. **Rubric**: LLM chấm theo tiêu chí viết sẵn, mở rộng RL sang việc không có đáp án duy nhất. **RLOO, ReMax, REINFORCE++**: bỏ mạng value. **Best-of-N**: lấy N mẫu, chọn điểm cao nhất; đường cơ sở đơn giản và rất mạnh.

> **Định luật Goodhart:** khi phần thưởng proxy thành mục tiêu, nó thôi là thước đo tốt. Điểm RM tăng mãi trong khi chất lượng thật tăng rồi **giảm** (Gao 2022). Vì vậy cần đánh giá độc lập ([[llm-judge]]).

```quiz
Q: Vai trò của phần phạt KL trong RLHF?
A: Giữ policy gần model tham chiếu, giảm reward hacking và giữ khả năng ngôn ngữ.
Q: DPO bỏ được mô hình phần thưởng bằng cách nào?
A: Dùng nghiệm đóng của bài toán RLHF để viết phần thưởng theo tỉ số log-xác suất của policy và reference, rồi thế vào Bradley–Terry.
Q: Loss DPO ở bước đầu tiên là bao nhiêu? Vì sao?
A: $\ln2\approx0{,}693$: policy bằng reference nên lề bằng 0 và $\sigma(0)=0{,}5$.
Q: Khi nào chọn KTO thay DPO?
A: Khi chỉ có nhãn tốt/xấu cho từng câu trả lời, không có cặp so sánh.
```
