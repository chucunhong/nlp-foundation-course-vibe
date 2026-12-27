---
id: tokenization
title: Tokenization: BPE, WordPiece, Unigram, byte
part: 1
level: 1
minutes: 45
prereq: tien-xu-ly xac-suat
---
Mô hình không thấy chữ, nó thấy **số nguyên**. Tokenizer quyết định cách cắt chữ thành các số đó, và gây ra nhiều hành vi khó hiểu của LLM: đếm chữ cái kém, làm toán lệch, tốn tiền hơn với tiếng Việt.

## Ba mức cắt và đánh đổi

- **Theo từ**: từ vựng khổng lồ, gặp từ lạ là bó tay (`[UNK]`).
- **Theo ký tự/byte**: không bao giờ gặp từ lạ, nhưng chuỗi dài gấp 4–5 lần.
- **Dưới từ (subword)**: từ hay gặp giữ nguyên, từ hiếm cắt nhỏ. Đây là lựa chọn của hầu hết LLM.

## BPE: gộp cặp hay gặp nhất

Bắt đầu từ ký tự. Lặp lại: đếm mọi cặp kề nhau, gộp cặp nhiều nhất thành ký hiệu mới, ghi luật gộp.

Ví dụ kinh điển với tần suất từ: `low`×5, `lower`×2, `newest`×6, `widest`×3.

1. Cặp `e s` xuất hiện 6+3 = 9 lần. Gộp thành `es`.
2. `es t` cũng 9 lần. Gộp thành `est`.
3. `l o` 5+2 = 7 lần. Gộp `lo`, rồi `low`.

Từ lạ `lowest` giờ cắt thành `low` + `est`, đúng hình thái dù chưa từng thấy.

::play bpe::

```python
from collections import Counter

def train_bpe(word_freq, n_merges):
    words = {tuple(w): f for w, f in word_freq.items()}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for p in zip(w, w[1:]): pairs[p] += f
        if not pairs: break
        best = max(pairs, key=pairs.get)           # ties: first pair seen
        merges.append(best)
        words = {tuple(apply_merge(w, best)): f for w, f in words.items()}
    return merges

def apply_merge(w, pair):
    out, i = [], 0
    while i < len(w):
        if tuple(w[i:i+2]) == pair: out.append(w[i] + w[i+1]); i += 2
        else: out.append(w[i]); i += 1
    return out

def encode(word, merges):
    w = list(word)
    for m in merges: w = apply_merge(w, m)         # replay merges in the order they were learned
    return w

merges = train_bpe({"low": 5, "lower": 2, "newest": 6, "widest": 3}, 6)
print(merges)
print(encode("lowest", merges), encode("newer", merges))
assert encode("lowest", merges) == ["low", "est"]
```

**BPE mức byte** (GPT-2 trở đi): chữ cái khởi đầu là 256 byte thay vì ký tự, nên mã hóa được mọi thứ, kể cả emoji, mà không cần `[UNK]`. Ký tự "ế" là 3 byte UTF-8; nếu từ vựng ít tiếng Việt, một chữ có thể tốn 2–3 token.

## WordPiece: gộp cặp "đáng gộp" nhất

BERT dùng tiêu chí khác: $\text{score}(a,b)=\frac{f(ab)}{f(a)\,f(b)}$. Nó ưu tiên cặp xuất hiện cùng nhau nhiều hơn mức ngẫu nhiên (giống PMI), chứ không chỉ nhiều. Khi mã hóa, nó so khớp dài nhất từ trái sang, mảnh giữa từ có tiền tố `##`.

## Unigram: bắt đầu nhiều rồi tỉa bớt

SentencePiece Unigram (T5, XLNet, nhiều model đa ngữ) làm ngược lại: khởi đầu với rất nhiều mảnh, mỗi mảnh có xác suất; bỏ dần mảnh ít ảnh hưởng tới likelihood nhất. Khi mã hóa, tìm cách cắt có tích xác suất cao nhất bằng Viterbi. Vì có xác suất, ta có thể **lấy mẫu** nhiều cách cắt khác nhau để tăng cường dữ liệu (subword regularization). BPE-dropout cho BPE khả năng tương tự.

```python
import math
def unigram_encode(text, logp):
    best = [(0.0, [])] + [(-math.inf, None)] * len(text)
    for i in range(1, len(text) + 1):
        for j in range(max(0, i - 8), i):
            piece = text[j:i]
            if piece in logp and best[j][0] + logp[piece] > best[i][0]:
                best[i] = (best[j][0] + logp[piece], best[j][1] + [piece])
    return best[-1]

P = {"un": .1, "related": .05, "rel": .02, "ated": .02, "u": .01, "n": .01, "unrel": .001}
print(unigram_encode("unrelated", {k: math.log(v) for k, v in P.items()}))
```

## So sánh

| | Học thế nào | Mã hóa thế nào | Dùng ở |
|---|---|---|---|
| BPE | gộp cặp nhiều nhất | phát lại luật gộp | GPT, LLaMA, Qwen, DeepSeek |
| WordPiece | gộp cặp có điểm cao nhất | khớp dài nhất | BERT |
| Unigram | tỉa từ tập lớn | Viterbi | T5, ALBERT, XLNet |
| Byte/ký tự | không học | 1 byte = 1 token | ByT5, CANINE |

**SentencePiece** là thư viện, không phải thuật toán: nó coi khoảng trắng là ký tự `▁` nên không cần tách từ trước, và hỗ trợ cả BPE lẫn Unigram.

## Bỏ tokenizer?

- **BLT** (Byte Latent Transformer): gom byte thành "patch" dài ngắn tùy entropy; chỗ khó đoán thì cắt mịn.
- **H-Net**: học luôn ranh giới cắt cùng với mô hình, theo nhiều tầng.
- **MegaByte, SpaceByte, MambaByte**: các cách khác để byte trở nên khả thi.
- **SuperBPE**: cho phép gộp vượt qua khoảng trắng nên ít token hơn.

::more Cắt bớt từ vựng cho model nhỏ::

Model đa ngữ nhỏ có thể dành **phần lớn** tham số cho bảng embedding: từ vựng 250.000 × 384 chiều là 96 triệu số. Nếu chỉ dùng tiếng Việt, ta bỏ các hàng không bao giờ gặp ([Abdaoui và cộng sự 2020](https://arxiv.org/abs/2010.05609)): đếm token trên kho của mình, giữ token đã gặp cùng token đặc biệt và token byte, đánh số lại, sao chép đúng các hàng đó. Không cần huấn luyện lại; với văn bản chỉ gồm token còn giữ, đầu ra của encoder **y hệt**.

```python
import numpy as np
V, d = 250_000, 384; layers, other = 12, 12 * (4 * d * d + 2 * d * 4 * d)                      # a small multilingual encoder
for keep in (V, 40_000, 15_000): emb = keep * d; print(f"vocabulary {keep:7,}: embeddings {emb / 1e6:5.1f}M of {(emb + other) / 1e6:5.1f}M parameters ({emb / (emb + other):.0%})")
rng = np.random.default_rng(0); E = rng.normal(size=(1000, 8)); used = np.array([0, 1, 2, 17, 305, 640]); remap = {int(o): n for n, o in enumerate(used)}
text = [1, 305, 17, 640, 2]; small = E[used]; print("same vectors after trimming:", np.array_equal(E[text], small[[remap[t] for t in text]]))
```

Với model **sinh chữ**, bỏ token còn đổi cả phân phối softmax (xác suất của token bị bỏ chia lại cho phần còn lại), nên phải đo lại. Và phải giữ token byte, nếu không thì gặp chữ lạ là hỏng.

**Vì sao tokenizer có thể nhanh hơn hàng chục lần?** Khi GPU đủ nhanh, tách token trên CPU có thể thành nút thắt. Bản [tokenizers v1](https://huggingface.co/blog/tokenizers-v1) cho ra đúng các id cũ nhưng: tìm chỗ cắt bằng phép toán bit song song (SIMD) thay cho regex; gộp trong một bộ đệm cấp sẵn thay vì tạo chuỗi mới; **nhớ kết quả của từ đã gặp**; và mỗi luồng có bộ nhớ riêng nên không phải chờ khóa. Mẹo nhớ từ đã gặp hiệu quả nhờ định luật Zipf: vài nghìn từ chiếm phần lớn văn bản.

::end::

## Hậu quả thực tế

- "strawberry có mấy chữ r?" khó vì mô hình thấy vài token chứ không thấy chữ cái.
- `9.11` và `9.9`, số dài: cách cắt chữ số ảnh hưởng khả năng số học. LLaMA 1–2 cắt từng chữ số; GPT-4 và LLaMA 3 gộp nhóm tối đa 3.
- Ngôn ngữ ít tài nguyên tốn nhiều token hơn: đắt hơn và cửa sổ ngữ cảnh ngắn đi.

> **Bẫy:** khoảng trắng là một phần của token. `"Hà"` và `" Hà"` là hai token khác nhau; prompt kết thúc bằng dấu cách thường làm kết quả tệ đi.

**Token lỗi** (glitch token): tokenizer học trên một kho, model học trên kho khác. Token có trong từ vựng nhưng gần như vắng trong dữ liệu huấn luyện, như ` SolidGoldMagikarp` ở GPT-2/3, giữ embedding gần như ngẫu nhiên và khiến model nói nhảm. Cách tìm: các hàng của ma trận embedding có chuẩn bất thường, hoặc hỏi model lặp lại từng token.

```quiz
Q: BPE và WordPiece khác nhau ở tiêu chí gộp thế nào?
A: BPE gộp cặp có tần suất cao nhất. WordPiece gộp cặp có $f(ab)/(f(a)f(b))$ cao nhất, tức đi cùng nhau nhiều hơn mức tình cờ.
Q: Vì sao BPE mức byte không cần `[UNK]`?
A: Mọi văn bản đều là dãy byte, và cả 256 byte đều có trong từ vựng.
Q: Vì sao Unigram cho phép lấy mẫu nhiều cách cắt?
A: Vì mỗi mảnh có xác suất, nên mỗi cách cắt có xác suất; có thể lấy mẫu thay vì luôn chọn cách tốt nhất.
Q: SentencePiece là thuật toán gì?
A: Nó là thư viện, chạy được BPE hoặc Unigram, và coi khoảng trắng như một ký tự thường.
```
