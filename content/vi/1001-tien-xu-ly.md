---
id: tien-xu-ly
title: Tiền xử lý văn bản và khoảng cách chuỗi
part: 1
level: 1
minutes: 30
---
Trước khi có mô hình, phải trả lời câu hỏi tưởng dễ: hai chuỗi này có "giống nhau" không? Bài này xử lý chuẩn hóa chữ, tách từ tiếng Việt và khoảng cách sửa.

## Chuẩn hóa Unicode: lỗi kinh điển của tiếng Việt

Chữ "ế" có thể lưu là **một** ký tự (dạng dựng sẵn, NFC) hoặc **ba** ký tự: e + dấu mũ + dấu sắc (dạng tổ hợp, NFD). Nhìn y hệt nhưng so sánh `==` ra sai, và tokenizer cắt khác nhau.

```python
import unicodedata as ud, re

a, b = "Tiếng Việt", ud.normalize("NFD", "Tiếng Việt")
print(a, b, "equal?", a == b, "lengths", len(a), len(b))
print("equal after NFC?", ud.normalize("NFC", a) == ud.normalize("NFC", b))

def strip_accents(s):
    s = ud.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))   # đ has no decomposition
    return "".join(c for c in s if ud.category(c) != "Mn")

print(strip_accents("Đường đến trường"))
assert strip_accents("Đường đến trường") == "Duong den truong"
```

::play editdist::

**NFKC** mạnh tay hơn: gộp cả ký tự "tương thích" như `ﬁ`→`fi`, `①`→`1`. Tốt cho tìm kiếm, nhưng làm mất thông tin.

## Các bước truyền thống

| Bước | Làm gì | Còn dùng không? |
|---|---|---|
| Hạ chữ thường | `Hà Nội`→`hà nội` | Có trong BM25; LLM thì không |
| Bỏ stopword | bỏ "là", "của", "the" | IDF đã tự làm việc này |
| Stemming (Porter) | cắt đuôi theo luật: *running*→*run* | Tìm kiếm tiếng Anh |
| Lemmatization | về dạng từ điển: *better*→*good* | Phân tích ngôn ngữ |
| Tách câu | dấu chấm trong "TP. Huế" hay "3.5" không kết thúc câu | Có, khi cắt đoạn cho RAG |
| Truecasing | trả lại chữ hoa: *hà nội*→*Hà Nội* | Chữ từ nhận dạng giọng nói |
| Tách từ | "học sinh" là 1 từ | Tiếng Việt, Trung, Nhật, Thái |

Tiếng Việt không biến hình nên không cần stemming, nhưng **ranh giới từ** lại khó: "học sinh học sinh học" = *học sinh / học / sinh học*.

## Tách từ bằng so khớp dài nhất

Cách đơn giản nhất: tại mỗi vị trí, lấy từ dài nhất có trong từ điển. Nó tham lam nên dễ sai ở câu nhập nhằng. Quy hoạch động trên xác suất từ (unigram) cân nhắc mọi cách tách:

```python
import math
freq = {"học": 50, "sinh": 20, "học sinh": 40, "sinh học": 30}
total = sum(freq.values())

def greedy(syl):
    out, i = [], 0
    while i < len(syl):
        n = next(k for k in (3, 2, 1) if k == 1 or " ".join(syl[i:i+k]) in freq and i + k <= len(syl))
        out.append(" ".join(syl[i:i+n])); i += n
    return out

def best_split(syl):
    best = [(0.0, [])] + [(-math.inf, [])] * len(syl)       # best[i]: best score for the first i syllables
    for i in range(1, len(syl) + 1):
        for k in range(1, min(3, i) + 1):
            w = " ".join(syl[i-k:i]); s = best[i-k][0] + math.log(freq.get(w, 0.01) / total)
            if s > best[i][0]: best[i] = (s, best[i-k][1] + [w])
    return best[-1][1]

s = "học sinh học sinh học".split()
print("greedy      :", greedy(s)); print("unigram + DP:", best_split(s))
```

Cả hai đều cho *học sinh / học sinh / học*, tức là **sai**. Unigram chọn vậy vì "học sinh" (40) phổ biến hơn "sinh học" (30); nó không biết từ nào đứng cạnh từ nào. Muốn đúng phải có ngữ cảnh, ví dụ gán nhãn chuỗi bằng [[hmm-crf]]. Hãy sửa tần suất "sinh học" thành 60 rồi chạy lại. Công cụ thực tế cho tiếng Việt: VnCoreNLP, underthesea, PyVi.

## Khoảng cách sửa (Levenshtein)

Số thao tác chèn, xóa, thay ít nhất để biến chuỗi này thành chuỗi kia. Quy hoạch động:

$$D_{i,j}=\min\begin{cases}D_{i-1,j}+1&\text{xóa}\\D_{i,j-1}+1&\text{chèn}\\D_{i-1,j-1}+[a_i\ne b_j]&\text{thay hoặc giữ}\end{cases}$$

::math::
**Nghĩa.** $D_{i,j}$ là số lần sửa ít nhất để biến $i$ chữ đầu của từ $a$ thành $j$ chữ đầu của từ $b$. $[a_i\ne b_j]$ bằng 1 nếu hai chữ khác nhau, bằng 0 nếu giống.

**Vì sao.** Chữ cuối cùng chỉ có ba cách xử lý: xóa, chèn, hoặc thay/giữ. Mỗi cách đưa về một bài **nhỏ hơn đã giải rồi**, nên chỉ cần lấy cách rẻ nhất.

**Ví dụ.** "ba" thành "bà". Đã biết $D_{1,1}=0$ (b giống b), $D_{1,2}=D_{2,1}=1$. Vậy $D_{2,2}=\min(1+1,\ 1+1,\ 0+1)=1$: thay một chữ là xong.
::endmath::

```python
def edit_distance(a, b):
    D = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (a[i-1] != b[j-1]))
    return D[-1][-1]

assert edit_distance("kitten", "sitting") == 3
ref, hyp = "tôi đi học ở hà nội".split(), "tôi học ở hà nội nhé".split()
print("word error rate:", edit_distance(ref, hyp) / len(ref))
```

Cùng một thuật toán nhưng chạy trên **từ** cho ra **WER**, độ đo của nhận dạng giọng nói; chạy trên **ký tự** cho ra **CER**.

**Biến thể:** Damerau (thêm phép đổi chỗ hai ký tự kề), Hamming (chỉ thay, cùng độ dài), Jaro–Winkler (tên người), LCS (nền của ROUGE-L), Needleman–Wunsch và Smith–Waterman (căn chuỗi có trọng số).

## Khớp theo âm: Soundex

Tên người viết sai chính tả thường vẫn **đọc giống nhau**. Soundex (1918) giữ chữ đầu, đổi phụ âm còn lại thành 6 nhóm số, bỏ nguyên âm, cắt còn 4 ký tự. Metaphone làm kỹ hơn. Ý tưởng "băm để thứ giống nhau rơi cùng chỗ" quay lại ở LSH ([[ann]]).

```python
CODE = {c: d for d, cs in {"1": "bfpv", "2": "cgjkqsxz", "3": "dt", "4": "l", "5": "mn", "6": "r"}.items() for c in cs}
def soundex(name):
    s = name.lower(); out, prev = s[0].upper(), CODE.get(s[0], "")
    for c in s[1:]:
        d = CODE.get(c, "")
        if d and d != prev: out += d
        if c not in "hw": prev = d                       # h and w do not separate equal codes, vowels do
    return (out + "000")[:4]
for a, b in (("Robert", "Rupert"), ("Smith", "Smyth"), ("Ashcraft", "Ashcroft"), ("Nguyen", "Nguyenn"), ("Tran", "Pham")): print(a, soundex(a), b, soundex(b))
assert soundex("Robert") == "R163" and soundex("Ashcraft") == "A261" and soundex("Tymczak") == "T522"
```

## Tìm văn bản gần trùng: Jaccard, MinHash, SimHash

Khử trùng lặp là bước bắt buộc khi làm dữ liệu pretrain. **Jaccard** của hai tập n-gram: $\frac{|A\cap B|}{|A\cup B|}$. Với hàng tỷ tài liệu không thể so từng cặp, nên dùng **MinHash**: với một hàm băm ngẫu nhiên, xác suất hai tập có cùng giá trị băm nhỏ nhất đúng bằng Jaccard.

```python
import hashlib
def shingles(s, n=3): return {s[i:i+n] for i in range(len(s) - n + 1)}
def h(seed, x): return int.from_bytes(hashlib.blake2b(f"{seed}|{x}".encode(), digest_size=8).digest(), "big")
def minhash(S, k=256): return [min(h(seed, x) for x in S) for seed in range(k)]

A = shingles("mô hình ngôn ngữ lớn học từ dữ liệu rất lớn")
B = shingles("mô hình ngôn ngữ lớn học từ dữ liệu khổng lồ")
true = len(A & B) / len(A | B)
est = sum(x == y for x, y in zip(minhash(A), minhash(B))) / 256
print(f"true Jaccard {true:.3f}, MinHash estimate {est:.3f}")
assert abs(true - est) < 0.12
```

## Từ vựng không bao giờ đủ: định luật Heaps

Đọc $n$ từ thì gặp bao nhiêu từ khác nhau? **Heaps**: $V(n)=Kn^\beta$, tiếng Anh thường có $\beta\approx0{,}4$–$0{,}6$. Số mũ dương nghĩa là từ mới **không bao giờ hết**, nên từ điển cố định luôn gặp từ lạ. Đó là lý do có subword ([[tokenization]]). Heaps là hệ quả của Zipf ([[lich-su]]).

**Tính tay:** $K=40,\beta=0{,}5$. Đọc 1 triệu từ gặp $40\cdot1000=40.000$ từ khác nhau; đọc 100 triệu gặp $400.000$. Dữ liệu gấp 100, từ vựng gấp 10.

```python
import numpy as np
rng = np.random.default_rng(0); text = rng.zipf(1.8, 1_000_000)                  # word ids drawn from a power law, exponent 1.8
ns = [1000, 10_000, 100_000, 1_000_000]; V = [len(np.unique(text[:n])) for n in ns]
beta, logK = np.polyfit(np.log(ns), np.log(V), 1)
print(dict(zip(ns, V)), f"beta = {beta:.2f} (theory 1/1.8 = {1/1.8:.2f}), K = {np.exp(logK):.1f}"); assert abs(beta - 1/1.8) < .05
```

```quiz
Q: Vì sao phải chuẩn hóa NFC trước khi xử lý tiếng Việt?
A: Cùng một chữ có thể được mã hóa bằng một hoặc nhiều ký tự Unicode; không chuẩn hóa thì so khớp, đếm và tokenize đều sai lệch.
Q: Độ phức tạp của Levenshtein giữa hai chuỗi dài $m$ và $n$?
A: $O(mn)$ thời gian; bộ nhớ có thể giảm còn $O(\min(m,n))$ vì chỉ cần hàng trước đó.
Q: WER có thể vượt 100% không?
A: Có. Nếu hệ thống chèn nhiều từ thừa, số lỗi có thể lớn hơn số từ tham chiếu.
Q: MinHash ước lượng đại lượng nào, và vì sao hiệu quả?
A: Ước lượng độ tương đồng Jaccard bằng chữ ký ngắn cố định, không cần giữ cả tập n-gram; kết hợp LSH để chỉ so các cặp có khả năng trùng.
```
