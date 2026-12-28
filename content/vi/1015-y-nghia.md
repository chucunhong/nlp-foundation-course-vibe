---
id: y-nghia
title: Từ hình thái đến ngữ dụng: máy hữu hạn trạng thái, nghĩa, đồ thị tri thức
part: 1
level: 2
minutes: 45
prereq: cu-phap word-embedding
---
"Bạn có mang ô không?" Hiểu câu này cần biết "ô" là cái ô chứ không phải ô vuông, biết ai mang gì, và biết người hỏi có lẽ đang muốn **mượn ô**. Mỗi bước là một tầng ngôn ngữ học.

## Các tầng của ngôn ngữ

| Tầng | Câu hỏi | Bài toán NLP | Công cụ cổ điển |
|---|---|---|---|
| Âm vị | âm nào phân biệt nghĩa? | nhận dạng, tổng hợp giọng | HMM |
| Hình thái | từ ghép từ mảnh nào? | tách gốc, tách từ | máy hữu hạn trạng thái |
| Cú pháp | từ nối với nhau ra sao? | phân tích cây | CKY ([[cu-phap]]) |
| Ngữ nghĩa | câu nói điều gì? | WSD, SRL, AMR | từ điển, logic |
| Diễn ngôn | các câu nối thế nào? | đồng sở chỉ, quan hệ RST | luật, xếp hạng cặp |
| Ngữ dụng | người nói **muốn** gì? | ý định, hàm ý, mỉa mai | lý thuyết trò chơi |

Ngành cũ xây từng mô-đun cho từng tầng, lỗi tầng dưới dồn lên tầng trên. LLM học mọi tầng cùng lúc, nhưng bảng này vẫn là cách tốt nhất để **gọi tên một lỗi**: model sai ở nghĩa từ, ở vai, hay ở hàm ý?

## Máy hữu hạn trạng thái

**Automat hữu hạn** (FSA) là đồ thị trạng thái, mỗi cung đọc một ký hiệu; biểu thức chính quy là cách viết khác của nó. **Bộ chuyển hữu hạn** (FST) có thêm đầu ra trên mỗi cung, nên biến chuỗi này thành chuỗi kia. Điều hay: đổi chỗ vào và ra thì cùng một máy chạy **ngược**, vừa sinh từ vừa phân tích từ.

```python
VOWELS_ETC, HISS = "abcdefghijklmnopqrtuvwy", "sxz"                  # HISS: plural takes -es
arcs = []                                                            # (state, input, output, next state)
for q in ("plain", "hiss"):
    arcs += [(q, c, c, "plain") for c in VOWELS_ETC] + [(q, c, c, "hiss") for c in HISS] + [(q, "+SG", "", "end")]
arcs += [("plain", "+PL", "s", "end"), ("hiss", "+PL", "es", "end")]

def transduce(s, arcs, start="plain", final="end"):
    todo, results = [(start, 0, "")], set()
    while todo:                                                      # explore every path: the machine is nondeterministic
        q, i, out = todo.pop()
        if q == final and i == len(s): results.add(out)
        todo += [(r, i + len(a), out + b) for p, a, b, r in arcs if p == q and s.startswith(a, i)]
    return sorted(results)

inverse = [(p, b, a, r) for p, a, b, r in arcs]                      # swap input and output: generation becomes analysis
print("generate:", transduce("fox+PL", arcs), transduce("cat+PL", arcs))
guesses = transduce("foxes", inverse); print("analyse :", guesses)
print("with a lexicon:", [g for g in guesses if g.split("+")[0] in {"fox", "cat", "axe"}])
assert transduce("fox+PL", arcs) == ["foxes"] and "fox+PL" in guesses
```

Máy đưa ra vài cách phân tích; từ điển chọn. FST từng là xương sống của phân tích hình thái (Koskenniemi 1983), kiểm chính tả và nhận dạng giọng nói (**WFST**: ghép âm, từ điển, mô hình ngôn ngữ thành một đồ thị). Ngày nay nó sống lại trong **giải mã có ràng buộc** ([[giai-ma]]): regex được dịch thành automat để biết token nào còn hợp lệ.

**Thang Chomsky** xếp sức mạnh: chính quy (automat) ⊂ phi ngữ cảnh (ngăn xếp) ⊂ cảm ngữ cảnh ⊂ đệ quy đếm được (máy Turing). Automat không đếm được ngoặc lồng sâu tùy ý; ngăn xếp thì được ([[bieu-dat]]).

## Nghĩa của từ và ai làm gì cho ai

- **WordNet**: các nhóm đồng nghĩa nối bằng quan hệ *là một loại* (hypernym), *là bộ phận* (meronym), trái nghĩa.
- **Phân biệt nghĩa từ** (WSD): chọn đúng nghĩa trong ngữ cảnh. Đường cơ sở khó thắng: luôn lấy nghĩa phổ biến nhất. **Lesk**: chọn nghĩa có định nghĩa trùng nhiều từ nhất với câu.
- **Tự tìm ra nghĩa** (WSI): không có từ điển thì gom các ngữ cảnh của một từ thành cụm, mỗi cụm coi là một nghĩa ([Schütze 1998](https://aclanthology.org/J98-1004/)). **Thay từ trong ngữ cảnh** (lexical substitution) hỏi từ nào thế được vào chỗ đó, nên không cần danh sách nghĩa.
- **Gán vai nghĩa** (SRL): "An tặng Bình sách" và "Bình được An tặng sách" có cùng vai: người cho, người nhận, vật. Dữ liệu: PropBank, FrameNet.
- **AMR**: cả câu thành một đồ thị khái niệm; hai câu cùng nghĩa ra cùng đồ thị. Đo bằng **Smatch** (F1 trên bộ ba).
- **Dạng logic**: `∃x. sách(x) ∧ tặng(An, Bình, x)`; phân tích ngữ nghĩa ngày nay thường là text-to-SQL.

```python
senses = {"đường (thực phẩm)": "chất ngọt màu trắng dùng để pha nước uống và nấu ăn",
          "đường (giao thông)": "lối đi cho người và xe chạy qua lại trong thành phố"}
STOP = set("và để cho trong tôi có một đang".split())
def lesk(sentence, senses):
    ctx = set(sentence.lower().split()) - STOP
    return {s: sorted(ctx & (set(d.split()) - STOP)) for s, d in senses.items()}
for s in ("cho thêm đường vào nước uống", "xe chạy kín đường thành phố", "đường này xấu quá"):
    o = lesk(s, senses); best = max(o, key=lambda k: len(o[k]))
    print(f"{s!r}: {best if o[best] else 'no overlap, cannot decide'}  {o[best]}")
```

Câu thứ ba không trùng chữ nào nên Lesk bó tay: đó là lý do embedding theo ngữ cảnh ([[ho-model]]) thay thế nó.

## Đồ thị tri thức

**Ontology** quy định các loại thực thể và quan hệ; **đồ thị tri thức** (Freebase, Wikidata, DBpedia) là tập bộ ba (đầu, quan hệ, đuôi). Đồ thị luôn thiếu, nên cần **đoán cạnh thiếu**. **TransE** (2013) coi quan hệ là một phép tịnh tiến: $\mathbf h+\mathbf r\approx\mathbf t$, học bằng cách đẩy bộ ba đúng gần hơn bộ ba bị phá một lề $\gamma$.

```python
import numpy as np
rng = np.random.default_rng(0)
pairs = [("Hà Nội", "Việt Nam"), ("Paris", "Pháp"), ("Tokyo", "Nhật"), ("Rome", "Ý"), ("Berlin", "Đức"), ("Cairo", "Ai Cập"), ("Lima", "Peru"), ("Oslo", "Na Uy")]
E = [x for p in pairs for x in p]; ix = {e: i for i, e in enumerate(E)}
train = [(ix[c], 0, ix[n]) for c, n in pairs] + [(ix[c], 1, ix[n]) for c, n in pairs[:6]]     # 0 = located in, 1 = capital of
test = [(ix[c], 1, ix[n]) for c, n in pairs[6:]]                                             # two capital facts are missing
X, R = rng.normal(size=(len(E), 16)), rng.normal(size=(2, 16)) * .1
for step in range(6000):
    h, r, t = train[rng.integers(len(train))]; bad = rng.integers(len(E))
    if bad == t: continue
    good_d, bad_d = X[h] + R[r] - X[t], X[h] + R[r] - X[bad]
    if 1 + good_d @ good_d - bad_d @ bad_d > 0:                                              # margin violated
        X[h] -= .02 * (good_d - bad_d); R[r] -= .02 * (good_d - bad_d); X[t] += .02 * good_d; X[bad] -= .02 * bad_d
    X /= np.maximum(1, np.linalg.norm(X, axis=1, keepdims=True))
for h, r, t in test:
    d = ((X[h] + R[r] - X) ** 2).sum(1); d[h] = np.inf; o = np.argsort(d)
    print(E[h], "is the capital of", [E[i] for i in o[:3]], "rank of the truth:", int(np.where(o == t)[0][0]) + 1)
```

Model chưa từng thấy "Lima là thủ đô của Peru", nhưng thấy "Lima nằm ở Peru" và thấy hai quan hệ đi đôi ở sáu nước khác. Giới hạn của TransE: quan hệ **đối xứng** ($h+r=t$ và $t+r=h$ buộc $r=0$) và **một–nhiều**. Các bản sau sửa: DistMult, ComplEx, **RotatE** (quan hệ là phép quay). Đo bằng MRR và Hits@k. Dùng trong RAG: [[rag-nang-cao]].

**Mạng nơ-ron trên đồ thị** (GNN) đi xa hơn từng bộ ba: mỗi nút gom thông tin từ láng giềng, $h_v\leftarrow\phi\big(h_v,\sum_{u\in N(v)}\psi(h_u)\big)$, lặp $L$ lần thì thấy xa $L$ bước. Transformer có thể xem như GNN trên đồ thị **đầy đủ**, còn trọng số attention là cạnh học được.

## Ngữ dụng: điều không nói ra

- **Hành động lời nói** (Austin, Searle): "Ở đây lạnh nhỉ" có thể là lời nhờ đóng cửa sổ.
- **Phương châm Grice**: nói đủ, nói thật, nói đúng chuyện, nói rõ. Hàm ý sinh ra khi người nghe giả định người nói tuân theo chúng. "Vài sinh viên đỗ" ngụ ý *không phải tất cả*.
- **Tiền giả định**: "An đã bỏ thuốc lá" ngầm nói An từng hút.

**Rational Speech Acts** (Frank & Goodman 2012) biến Grice thành Bayes. Người nghe ngây thơ $L_0$ hiểu theo nghĩa đen; người nói $S_1$ chọn câu giúp $L_0$ đoán đúng; người nghe thật $L_1$ suy ngược từ $S_1$.

**Tính tay.** Có ba vật: vuông xanh, tròn xanh, vuông đỏ. Bạn nghe một từ "xanh". Nghĩa đen: 50/50 giữa hai vật xanh. Nhưng nếu muốn chỉ *tròn xanh*, người nói có từ "tròn" rõ hơn hẳn: $S_1(\text{xanh}\mid\text{tròn xanh})=\frac{0{,}5}{0{,}5+1}=\frac13$. Với *vuông xanh*, "xanh" và "vuông" mơ hồ như nhau: $\frac12$. Vậy $L_1(\text{vuông xanh}\mid\text{xanh})=\frac{1/2}{1/2+1/3}=0{,}6$.

```python
objects, words = ["vuông xanh", "tròn xanh", "vuông đỏ"], ["xanh", "đỏ", "vuông", "tròn"]
M = np.array([[w in o.split() for o in objects] for w in words], float)       # literal meaning: word x object
def rsa(M, alpha=1.):
    L0 = M / M.sum(1, keepdims=True)                                          # literal listener
    S1 = L0 ** alpha * M; S1 /= S1.sum(0, keepdims=True)                      # speaker prefers informative words
    return L0, S1, S1 / S1.sum(1, keepdims=True)                              # pragmatic listener
for a in (1, 4):
    L0, S1, L1 = rsa(M, a); print(f"alpha {a}: hearing 'xanh'  literal {L0[0].round(2)}  pragmatic {L1[0].round(2)}")
assert abs(rsa(M)[2][0, 0] - .6) < 1e-9
```

::play rsa::

LLM xử lý hàm ý thông thường khá tốt nhờ huấn luyện theo sở thích con người, nhưng vẫn hay hiểu lời nhờ gián tiếp theo nghĩa đen, bỏ qua tiền giả định sai trong câu hỏi, và khó nhận ra mỉa mai.

## Diễn ngôn

**Đồng sở chỉ**: gom mọi cụm chỉ cùng một thực thể ("Lan … cô ấy … nữ bác sĩ"). Bản nơ-ron đầu cuối (Lee 2017) chấm điểm mọi cặp đoạn. **Winograd schema**: "Chiếc cúp không vừa cái vali vì *nó* quá to": đại từ chỉ cái gì phụ thuộc hiểu biết đời thường. **RST** nối các câu bằng quan hệ (nguyên nhân, tương phản, chi tiết). Trong RAG, đồng sở chỉ là lý do phải viết lại câu hỏi nối tiếp và thêm ngữ cảnh cho từng đoạn ([[rag]]).

**Mạch lạc cục bộ.** *Centering theory* (Grosz, Joshi, Weinstein 1995): mỗi câu có một thực thể trung tâm; đoạn văn dễ đọc khi trung tâm ít đổi. **Entity grid** (Barzilay & Lapata) lập bảng thực thể × câu, ghi vai (chủ ngữ, tân ngữ, vắng mặt) rồi đếm các bước chuyển để chấm độ mạch lạc. Có thể dùng để phát hiện đoạn văn do máy ghép lại lộn xộn.

**Hội thoại** có cấu trúc riêng: lượt lời, **cặp kề** (hỏi–đáp, chào–chào), sửa lời ("ý tôi là…"), và tạo **nền chung** (xác nhận đã hiểu). Trợ lý giọng nói ngắt lời sai chỗ là lỗi ở tầng này ([[tieng-noi]]).

```quiz
Q: FST khác FSA ở đâu, và vì sao chạy ngược được?
A: Mỗi cung của FST có cả ký hiệu vào và ra. Đổi chỗ hai ký hiệu thì được máy đảo: từ sinh từ thành phân tích từ.
Q: TransE không biểu diễn tốt loại quan hệ nào?
A: Quan hệ đối xứng (buộc $r=0$) và quan hệ một–nhiều (nhiều đuôi bị ép về cùng một điểm).
Q: Vì sao "vài sinh viên đỗ" được hiểu là "không phải tất cả"?
A: Người nghe giả định người nói cung cấp đủ thông tin; nếu tất cả đỗ thì đã nói "tất cả".
Q: Trong RSA, tăng $\alpha$ có nghĩa gì?
A: Người nói chọn từ rõ nghĩa nhất một cách dứt khoát hơn, nên người nghe suy ra hàm ý mạnh hơn.
```
