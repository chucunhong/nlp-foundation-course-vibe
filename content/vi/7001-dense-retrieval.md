---
id: dense-retrieval
title: Truy hồi bằng mạng nơ-ron: dense, ColBERT, SPLADE, rerank
part: 7
level: 2
minutes: 50
prereq: bm25 ho-model
---
BM25 cần trùng từ. Tìm "xe hơi" mà tài liệu viết "ô tô" là trượt. Các mô hình nơ-ron so **nghĩa**. Có bốn kiến trúc, khác nhau ở chỗ câu hỏi và tài liệu gặp nhau **lúc nào**.

| Kiến trúc | Tương tác | Tốc độ | Chất lượng |
|---|---|---|---|
| **Bi-encoder** (dense) | chỉ ở cuối: một tích vô hướng | rất nhanh, tính trước được | tốt |
| **Late interaction** (ColBERT) | từng token với từng token, sau khi mã hóa | nhanh, chỉ mục lớn | rất tốt |
| **Learned sparse** (SPLADE) | qua các từ trong từ vựng | nhanh, chỉ mục ngược | tốt |
| **Cross-encoder** (rerank) | từ lớp đầu tiên | chậm: chạy lại cho từng cặp | tốt nhất |

Hệ thực tế ghép chúng: tìm nhanh 100 ứng viên, rồi rerank còn 5–10.

::play retrieval::

## Bi-encoder: huấn luyện bằng đối lập

Mã hóa câu hỏi và tài liệu riêng rẽ, gộp token thành một vector (**mean pooling**, `[CLS]`, hoặc token cuối với model kiểu GPT), chuẩn hóa. Loss **InfoNCE**: trong lô, tài liệu của người khác là mẫu âm miễn phí.

$$\mathcal L=-\log\frac{e^{q\cdot d^+/\tau}}{\sum_{d\in\text{lô}}e^{q\cdot d/\tau}}$$

::math::
**Nghĩa.** Đây là softmax trên cả lô: tài liệu đúng $d^+$ chiếm bao nhiêu phần trong cuộc thi với mọi tài liệu khác? Loss là $-\log$ của phần đó. $\tau$ là nhiệt độ.

**Vì sao.** Nếu chỉ kéo cặp đúng lại gần, model sẽ dồn mọi vector về một điểm. Mẫu số bắt nó đồng thời đẩy tài liệu sai ra. $\tau$ nhỏ làm đối thủ sát nút nhất bị chú ý nhiều nhất.

**Ví dụ.** Độ giống: tài liệu đúng 0,8; hai tài liệu sai 0,6 và 0,2. $\tau=0{,}1$: tài liệu đúng chiếm 88%, loss 0,13. $\tau=1$: chỉ 42%, loss 0,86 dù thứ tự đã đúng: tín hiệu quá mờ.
::endmath::

$\tau$ nhỏ (0,01–0,05) khiến mô hình chú ý mẫu âm khó nhất.

**Mẫu âm khó** (giống nhưng sai, lấy từ BM25 hoặc chính model) là chìa khóa của chất lượng: DPR, ANCE, RocketQA. Cẩn thận **âm giả**: tài liệu thật ra đúng mà không được gán nhãn.

```python
import numpy as np
rng = np.random.default_rng(0); n, dim, out = 400, 40, 16
norm = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
Zt = rng.normal(size=(n, 8)); Aq, Ad = rng.normal(size=(2, 8, dim))                     # shared meaning, different surface "vocabulary"
Q, D = Zt @ Aq + .5 * rng.normal(size=(n, dim)), Zt @ Ad + .5 * rng.normal(size=(n, dim))
Wq, Wd = rng.normal(0, .1, (2, dim, out))
def recall1(a, b): return (norm(a) @ norm(b).T).argmax(1)
def step(idx, tau=.1, lr=.02):
    global Wq, Wd
    a, b = Q[idx] @ Wq, D[idx] @ Wd; na, nb = (np.linalg.norm(x, axis=1, keepdims=True) for x in (a, b)); a, b = a / na, b / nb
    S = a @ b.T / tau; P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    G = (P - np.eye(len(idx))) / tau / len(idx); ga, gb = G @ b, G.T @ a                # in-batch negatives: everyone else's document
    ga, gb = ((g - (g * x).sum(1, keepdims=True) * x) / nx for g, x, nx in ((ga, a, na), (gb, b, nb)))
    Wq -= lr * Q[idx].T @ ga; Wd -= lr * D[idx].T @ gb
test = np.arange(300, n); score = lambda: (recall1(Q[test] @ Wq, D[test] @ Wd) == np.arange(100)).mean()
print("recall@1 before", score())
for _ in range(1500): step(rng.choice(300, 64, replace=False))
print("recall@1 after ", score(), "(100 candidates, unseen pairs)")
```

::more Công thức huấn luyện năm 2026, xem qua một ví dụ mở::

[SPECTER3](https://allenai.org/blog/specter3) (Ai2) cho bài báo khoa học và bằng sáng chế: InfoNCE với mẫu âm trong lô → lấy thêm ứng viên bằng BM25 → **lọc âm giả** bằng cross-encoder (loại những tài liệu có thể thật ra liên quan) → chưng cất điểm từ một reranker mạnh hơn → Matryoshka và lượng tử hóa nhị phân để nén chỉ mục. Bài học hay: chưng cất giúp các việc *chưa gặp* nhưng làm giảm vài việc *đã huấn luyện*, nên họ tắt nó riêng cho những việc đó.

::end::

## Dòng tiến hóa của embedding câu

Trung bình word2vec → InferSent, USE → **Sentence-BERT** (2019) → **SimCSE** (cùng một câu qua dropout hai lần là cặp dương) → **E5, BGE, GTE** (hàng trăm triệu cặp) → **BGE-M3** (dense + sparse + đa vector) → embedding từ LLM: E5-Mistral, NV-Embed, **Qwen3-Embedding**, Gemini Embedding, EmbeddingGemma.

**Matryoshka (MRL)**: huấn luyện để $m$ chiều đầu cũng dùng được. Lưu 256 thay vì 1024 chiều mà mất rất ít. **Instruction embedding**: thêm mô tả nhiệm vụ trước câu hỏi. Đọc kỹ model card: quên tiền tố `query:`/`passage:` của E5 làm giảm chất lượng rõ rệt.

## Late interaction: ColBERT

Giữ vector của **mọi token**. Điểm là tổng, với mỗi token câu hỏi, của độ giống lớn nhất với một token tài liệu:

$$\text{MaxSim}(q,d)=\sum_{i\in q}\max_{j\in d}\ q_i\cdot d_j$$

::math::
**Nghĩa.** Với **mỗi** từ $i$ của câu hỏi, tìm từ giống nhất trong tài liệu ($\max_j$), rồi cộng các điểm đó lại ($\sum_i$).

**Vì sao.** $\max$: một ý trong câu hỏi chỉ cần được nhắc ở một chỗ, phần còn lại của tài liệu không làm loãng. $\sum$: mọi ý đều phải được đáp, thiếu ý nào mất điểm ý đó.

**Ví dụ.** Hỏi "lương thử việc". Tài liệu X khớp "lương" 0,9 và "thử việc" 0,8: 1,7. Tài liệu Y khớp "lương" tới 0,95 nhưng "thử việc" chỉ 0,1: 1,05. X thắng vì trả lời đủ cả hai ý.
::endmath::

**Tính tay:** câu hỏi 2 token; độ giống với 3 token tài liệu là $(0.9,0.1,0.2)$ và $(0.3,0.8,0.1)$. Điểm $=0.9+0.8=1.7$. Tài liệu dài nói nhiều chủ đề vẫn khớp được từng phần, thứ một vector duy nhất làm mờ đi.

Chỉ mục lớn hơn hàng chục lần; ColBERTv2/PLAID nén bằng tâm cụm + phần dư, token pooling gộp bớt token. **ColPali/ColQwen** áp dụng cho **ảnh trang tài liệu**: không cần OCR.

::more Token pooling: ít vector hơn cho ColBERT::

**Token pooling** gộp các token tài liệu giống nhau bằng phân cụm Ward rồi lấy trung bình; hệ số 4 nghĩa là còn khoảng một phần tư số vector. [Huấn luyện có tính tới việc gộp](https://huggingface.co/blog/token-pooling) (11/2026) áp dụng ý của Matryoshka: tính loss cả trên bản đã gộp. Ở hệ số 4, tỉ lệ nDCG@10 giữ được tăng từ 94,6% lên 97,8% trong thử nghiệm của tác giả.

::end::

## SPLADE: từ vựng làm không gian

Dùng đầu MLM của BERT cho mỗi tài liệu một trọng số trên toàn từ vựng, kể cả từ **không xuất hiện**: tài liệu về "ô tô" có trọng số cho "xe hơi".

$$w_t=\max_{i}\log\big(1+\text{ReLU}(z_{i,t})\big)$$

::math::
**Nghĩa.** $z_{i,t}$: đọc tới token $i$, model nghĩ tới từ $t$ mạnh cỡ nào. $w_t$ là trọng số cuối cùng của từ $t$ cho cả tài liệu.

**Vì sao.** ReLU cho số âm về 0, nên đa số từ có trọng số 0 và chỉ mục nhẹ. $\log$ hãm để một từ không lấn át tất cả, cùng ý với bão hòa của BM25. $\max$ giữ chỗ gợi mạnh nhất. Số 1 trong ngoặc để $\log1=0$.

**Ví dụ.** $z=7$ cho $\ln8=2{,}08$. $z=1$ cho $\ln2=0{,}69$. $z=-3$ cho 0. Điểm thô gấp 7 mà trọng số chỉ gấp 3.
::endmath::

Phạt để vector thưa, rồi dùng chỉ mục ngược như BM25. Họ hàng: doc2query, DeepCT, DeepImpact, uniCOIL. Thiếu nhãn cho lĩnh vực riêng? Cho LLM vài ví dụ để nó **sinh câu hỏi** cho từng đoạn, lọc lại rồi huấn luyện bộ truy hồi ([Promptagator](https://arxiv.org/abs/2209.11755), chỉ cần tối đa 8 ví dụ).

```python
def maxsim(q, d): return (q @ d.T).max(1).sum()
topics = norm(rng.normal(size=(12, 32))); near = lambda i, s=.15: topics[i] + s * rng.normal(size=32) / 32 ** .5
query = norm(np.array([near(0), near(1)]))
long_doc = norm(np.array([near(i) for i in range(12)]))                    # covers topics 0 and 1 among ten others
off_doc = norm(np.array([near(0), near(0), near(0), near(5)]))              # only topic 0
mean = lambda x: x.mean(0) / np.linalg.norm(x.mean(0))
print("single vector: long", round(mean(query) @ mean(long_doc), 3), " off-topic", round(mean(query) @ mean(off_doc), 3))
print("MaxSim:        long", round(maxsim(query, long_doc), 3), " off-topic", round(maxsim(query, off_doc), 3))

mlm_logits = np.array([[3., 2.2, -1, -2, .1], [-1, .5, 2., -3, -.5]]); words = ["ô_tô", "xe_hơi", "chạy", "chuối", "máy"]
w = np.log1p(np.maximum(mlm_logits, 0)).max(0); print("SPLADE:", {t: round(x, 2) for t, x in zip(words, w) if x > 0})
```

## Rerank

- **Pointwise**: monoBERT, bge-reranker, Cohere Rerank: chấm từng cặp.
- **Pairwise**: duoT5, PRP: so hai tài liệu.
- **Listwise**: RankGPT, RankZephyr: LLM xếp cả danh sách, trượt cửa sổ.
- **Suy luận trước khi chấm**: Rank1, ReasonRank; hữu ích cho câu hỏi khó như BRIGHT.
- **LTR cổ điển**: RankNet, LambdaMART: học xếp hạng từ đặc trưng.

## Đánh giá

BEIR, **MTEB/MMTEB**, MS MARCO, MIRACL (đa ngữ), BRIGHT (cần suy luận); cho tiếng Việt có Zalo Legal, VN-MTEB. Độ đo: [[do-do-truy-hoi]]. Điểm MTEB cao có thể do học trúng đề: thử trên dữ liệu của bạn.

```quiz
Q: Vì sao cross-encoder chính xác hơn bi-encoder nhưng không dùng tìm trên cả kho?
A: Nó cho câu hỏi và tài liệu tương tác từ lớp đầu, nhưng phải chạy lại model cho từng cặp nên không tính trước được.
Q: Mẫu âm trong lô là gì?
A: Tài liệu đúng của các câu hỏi khác trong cùng lô, được dùng làm mẫu sai mà không tốn thêm phép mã hóa.
Q: MaxSim tính thế nào?
A: Với mỗi token câu hỏi, lấy độ giống lớn nhất với một token tài liệu, rồi cộng lại.
Q: SPLADE khác BM25 ở hai điểm nào?
A: Trọng số từ do mạng học, và nó mở rộng sang các từ liên quan không xuất hiện trong văn bản.
```
