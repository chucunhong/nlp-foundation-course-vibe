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

::math::
**Nghĩa.** $r(y)$ là điểm model chấm cho câu trả lời. $y_w$ là câu người chọn, $y_l$ là câu bị loại. Chênh điểm càng lớn, xác suất $y_w$ thắng càng gần 1.

**Vì sao.** Chỉ **chênh lệch** có nghĩa: cộng 10 vào mọi điểm thì không đổi gì. $\sigma$ đổi chênh lệch thành xác suất, và chênh 0 cho đúng 50%. Loss là $-\log$ xác suất của điều người đã chọn, giống mọi loss trong khóa học.

**Ví dụ.** Model chấm đúng chiều, $r_w=2,r_l=1$: loss 0,31. Model chấm ngược, $r_w=1,r_l=2$: $\sigma(-1)=0{,}27$, loss 1,31. Chấm ngược bị phạt hơn gấp bốn.
::endmath::

**Tính tay:** $r_w=2,r_l=1$: $P=\sigma(1)=0.73$, loss $0.31$.

## RLHF với PPO

$$\max_\pi\ \mathbb E_{y\sim\pi}[r(y)]-\beta D_{KL}(\pi\|\pi_{ref})$$

::math::
**Nghĩa.** Tìm model $\pi$ có điểm thưởng trung bình cao nhất, **trừ tiền phạt** nếu nó đi xa bản gốc $\pi_{ref}$. $\mathbb E_{y\sim\pi}$ là trung bình trên các câu do chính model viết. $\beta$ là giá của mỗi đơn vị đi xa.

**Vì sao.** Bộ chấm điểm chỉ đáng tin với loại câu nó từng thấy. Đi quá xa thì điểm cao có thể chỉ là lừa được bộ chấm. Tiền phạt giữ model ở vùng còn tin được.

**Ví dụ.** $\beta=0{,}1$. Bản A: thưởng 5, KL 10, còn $5-1=4$. Bản B: thưởng 5,5, KL 30, còn $5{,}5-3=2{,}5$. Ta chọn A. Nếu bỏ phạt ($\beta=0$) thì B thắng, và B thường là bản học mánh.
::endmath::

Phần KL giữ model gần bản SFT. Thiếu nó, model tìm ra mánh lừa phần thưởng (**reward hacking**): dài dòng, nịnh, định dạng màu mè. PPO cần bốn mạng: policy, reference, reward, value. Hiệu quả nhưng nặng và khó chỉnh.

::play bon::

## DPO: bỏ vòng RL

Rafailov 2023: bài toán trên có nghiệm đóng $\pi^*\propto\pi_{ref}\,e^{r/\beta}$.

::math::
**Nghĩa.** Model tốt nhất $\pi^*$ chính là model gốc, với mỗi câu trả lời được **nhân thêm** hệ số $e^{r/\beta}$ rồi chia lại cho tổng bằng 1. Câu điểm cao được nhân nhiều, nhưng câu bản gốc không bao giờ viết thì vẫn bằng 0.

**Vì sao.** Đây là điểm cân bằng: tăng xác suất câu tốt thì lời điểm, nhưng đi xa bản gốc thì bị phạt KL. $\beta$ lớn là phạt nặng, hệ số gần 1, model gần như không đổi.

**Ví dụ.** Hai câu, bản gốc 50/50, điểm 1 và 0. $\beta=1$: trọng số $2{,}72$ và $1$, tức 73% và 27%. $\beta=0{,}5$: $e^2=7{,}39$, tức 88% và 12%.
::endmath::

Đảo lại, $r=\beta\log\frac{\pi}{\pi_{ref}}+\text{hằng số}$. Thế vào Bradley–Terry, hằng số triệt tiêu, còn một loss phân loại:

$$\mathcal L_{DPO}=-\log\sigma\left(\beta\Big[\log\tfrac{\pi(y_w)}{\pi_{ref}(y_w)}-\log\tfrac{\pi(y_l)}{\pi_{ref}(y_l)}\Big]\right)$$

::math::
**Nghĩa.** Trong ngoặc vuông: câu thắng đã được model **nâng lên bao nhiêu** so với bản gốc, trừ đi mức câu thua được nâng. Loss nhỏ khi câu thắng được nâng nhiều hơn.

**Vì sao.** Đây là công thức Bradley–Terry ở trên, chỉ thay điểm thưởng $r$ bằng $\beta\log\frac{\pi}{\pi_{ref}}$. Nhờ vậy model tự làm bộ chấm điểm, không cần mạng thứ hai.

**Ví dụ.** Câu thắng từ xác suất 0,10 lên 0,20: $\ln2=+0{,}693$. Câu thua từ 0,10 xuống 0,05: $-0{,}693$. Trong ngoặc là 1,386. Với $\beta=1$: $\sigma(1{,}386)=0{,}8$, loss 0,22, so với 0,693 lúc chưa học gì.
::endmath::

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
