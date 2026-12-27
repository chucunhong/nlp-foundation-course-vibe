---
id: cu-phap
title: Cú pháp: văn phạm, CKY, phân tích phụ thuộc
part: 1
level: 2
minutes: 35
prereq: hmm-crf
---
"Tôi thấy người đàn ông bằng ống nhòm": ai cầm ống nhòm? Câu là cây chứ không chỉ là chuỗi. LLM không cần cây tường minh, nhưng khái niệm này vẫn dùng khi sinh JSON hợp lệ, phân tích ngôn ngữ và nghiên cứu xem mô hình đã học được gì.

## Hai cách vẽ cây

- **Thành phần (constituency)**: cụm lồng nhau. `[S [NP tôi] [VP ăn [NP cơm]]]`.
- **Phụ thuộc (dependency)**: mỗi từ trỏ về từ chính của nó. `ăn → tôi (chủ ngữ)`, `ăn → cơm (tân ngữ)`. Hợp với ngôn ngữ trật tự tự do; chuẩn chung là Universal Dependencies.

## CKY: Viterbi trên cây

Với văn phạm phi ngữ cảnh ở dạng Chomsky (mỗi luật có đúng 2 con hoặc 1 từ), điền bảng theo độ dài đoạn. Đoạn $[i,j)$ là $A$ nếu có luật $A\to BC$ và điểm cắt $k$ sao cho $[i,k)$ là $B$, $[k,j)$ là $C$. Chi phí $O(n^3|G|)$. Gắn xác suất cho luật (**PCFG**) rồi lấy max thì được cây tốt nhất.

```python
from collections import defaultdict
rules = [("S", "NP", "VP", 1.), ("VP", "V", "NP", .6), ("VP", "VP", "PP", .4), ("NP", "NP", "PP", .3), ("PP", "P", "NP", 1.)]
lexicon = {"tôi": [("NP", .3)], "thấy": [("V", 1.)], "ông_ấy": [("NP", .2)], "bằng": [("P", 1.)], "ống_nhòm": [("NP", .2)]}

def cky(words):
    n = len(words); best = defaultdict(dict)                 # best[i, j][label] = (prob, tree)
    for i, w in enumerate(words):
        for A, p in lexicon[w]: best[i, i+1][A] = (p, f"({A} {w})")
    for size in range(2, n + 1):
        for i in range(n - size + 1):
            j = i + size
            for k in range(i + 1, j):
                for A, B, C, p in rules:
                    if B in best[i, k] and C in best[k, j]:
                        q = p * best[i, k][B][0] * best[k, j][C][0]
                        if q > best[i, j].get(A, (0,))[0]:
                            best[i, j][A] = (q, f"({A} {best[i, k][B][1]} {best[k, j][C][1]})")
    return best[0, n].get("S")

p, tree = cky("tôi thấy ông_ấy bằng ống_nhòm".split())
print(tree, p)
assert tree.startswith("(S (NP tôi) (VP (VP")
```

::play cky::

Vì luật `VP → VP PP` (0,4) nặng hơn `NP → NP PP` (0,3), mô hình chọn cách hiểu "thấy bằng ống nhòm". Đổi hai số rồi chạy lại để thấy cây lật.

## Phân tích phụ thuộc

- **Dựa trên chuyển trạng thái** (arc-standard, arc-eager): một ngăn xếp, một bộ đệm; mỗi bước chọn SHIFT, LEFT-ARC hoặc RIGHT-ARC. $O(n)$, tham lam. Bản nơ-ron: Chen & Manning 2014.
- **Dựa trên đồ thị**: chấm điểm mọi cặp từ rồi tìm cây khung lớn nhất (Chu–Liu/Edmonds hoặc Eisner). Bản nơ-ron: **biaffine** (Dozat & Manning 2017).

```python
def arc_standard(words, actions):
    stack, buf, arcs = ["ROOT"], list(words), []
    for a in actions:
        if a == "SHIFT": stack.append(buf.pop(0))
        elif a == "LEFT":  dep = stack.pop(-2); arcs.append((stack[-1], dep))     # top is the head
        elif a == "RIGHT": dep = stack.pop();   arcs.append((stack[-1], dep))     # second is the head
    return arcs

print(arc_standard(["tôi", "ăn", "cơm"], ["SHIFT", "SHIFT", "LEFT", "SHIFT", "RIGHT", "RIGHT"]))
```

**Đánh giá:** UAS (đúng từ chính), LAS (đúng cả từ chính và nhãn quan hệ); với cây thành phần là F1 theo cụm (PARSEVAL).

## Các tầng phân tích khác

Đồng sở chỉ (coreference), gán vai nghĩa (SRL), phân biệt nghĩa từ (WSD), AMR (đồ thị nghĩa), cấu trúc diễn ngôn (RST). Từng là các mô-đun riêng nối tiếp; nay thường được một mô hình học chung.

## Các văn phạm khác

- **CCG** (văn phạm phạm trù kết hợp): mỗi từ mang một "kiểu hàm". Động từ *ăn* có kiểu `(S\NP)/NP`: nhận một NP bên phải, rồi một NP bên trái, thành câu. Luật ghép rất ít, mọi thông tin nằm ở từ, và cú pháp đi song song với nghĩa logic. **Supertagging** gán kiểu cho từng từ, gần như đã phân tích xong câu.
- **TAG, HPSG, LFG**: giàu hơn văn phạm phi ngữ cảnh, tả được phụ thuộc xa và tương hợp giống, số.
- **Văn phạm từ vựng hóa** (Collins, Charniak): gắn từ chính vào mỗi luật PCFG, vì "ăn bằng đũa" và "ăn bằng cá" cần cây khác nhau dù cùng từ loại.

**Các thuật toán đi kèm:**

- **Shift-reduce**: đọc từ trái sang, đẩy từ vào ngăn xếp rồi gộp khi khớp vế phải của một luật. Là gốc của phân tích theo chuyển trạng thái ở trên và của trình biên dịch.
- **Inside–outside**: EM cho PCFG khi không có cây mẫu. *Inside* là xác suất một nút sinh ra đúng đoạn từ của nó (CKY đổi max thành **cộng**), *outside* là phần còn lại của câu. Tương tự forward–backward của [[hmm-crf]], nhưng trên cây.
- **Văn phạm đồng bộ** (synchronous CFG): mỗi luật sinh **hai** vế cùng lúc, một cho mỗi ngôn ngữ, ví dụ `NP → ⟨ADJ N, N ADJ⟩` cho "red car" ↔ "xe đỏ". Nền của dịch theo cụm phân cấp Hiero ([[dich-may]]).

## Liên hệ với hiện tại

- **Giải mã theo văn phạm**: LLM chỉ được chọn token mà văn phạm cho phép. JSON hợp lệ 100% là nhờ đây ([[giai-ma]]).
- **Structural probe** (Hewitt & Manning 2019): khoảng cách trên cây cú pháp hiện ra trong không gian embedding của BERT, dù không ai dạy.

```quiz
Q: CKY có độ phức tạp thế nào theo độ dài câu, và vì sao?
A: $O(n^3)$: có $O(n^2)$ đoạn, mỗi đoạn thử $O(n)$ điểm cắt.
Q: Cây phụ thuộc khác cây thành phần ở đâu?
A: Cây phụ thuộc nối trực tiếp từ với từ (từ chính → từ phụ), không có nút cụm trung gian.
Q: LAS khác UAS thế nào?
A: UAS chỉ cần đúng từ chính; LAS cần đúng cả nhãn quan hệ.
Q: Văn phạm phi ngữ cảnh còn dùng ở đâu trong LLM?
A: Giải mã có ràng buộc: ở mỗi bước chỉ cho phép token giữ đầu ra hợp lệ, ví dụ JSON hay SQL.
```
