---
id: tri-nho-dai
title: Trí nhớ dài: từ Neural Turing Machine đến Infini-attention và nén prompt
part: 4
level: 3
minutes: 45
prereq: tuyen-tinh sparse-attention
---
Cửa sổ ngữ cảnh luôn hữu hạn. Từ 2014 ngành thử đi thử lại một câu hỏi: **để quá khứ ở đâu, và đọc lại nó bằng cách nào?** Mọi cách đều là một điểm chọn trên ba trục: lưu nguyên hay nén, địa chỉ rõ hay trộn lẫn, kích thước cố định hay tăng dần.

## Bộ nhớ ngoài có thể học (2014–2016)

**Memory Networks** lưu mỗi câu thành một vector, đọc bằng attention, lặp vài vòng ("hop") để suy luận nhiều bước. **Neural Turing Machine** còn **ghi** được. Ma trận nhớ $M$, mỗi hàng một ô; địa chỉ tính theo nội dung:

$$w_i=\text{softmax}_i\big(\beta\cos(k,M_i)\big),\qquad r=\sum_iw_iM_i$$

::math::
**Nghĩa.** $k$ là thứ đang tìm, $M_i$ là nội dung ô nhớ $i$. So độ giống bằng $\cos$, đổi thành tỉ lệ $w_i$, rồi đọc ra hỗn hợp $r$ của các ô.

**Vì sao.** Không tra bằng số ô mà bằng **nội dung**, như nhớ ra bài hát nhờ một câu hát. Softmax khiến phép tra có đạo hàm nên học được; $\beta$ chỉnh nó rõ hay mờ.

**Ví dụ.** Hai ô giống 0,9 và 0,1. $\beta=1$: đọc 69% ô đầu, 31% ô sau, khá nhòe. $\beta=10$: 99,97% ô đầu, gần như tra đúng một ô.
::endmath::

$$M_i\leftarrow M_i\odot(1-w_i\,e)+w_i\,a$$

::math::
**Nghĩa.** Hai bước trên mỗi ô $i$: **xóa** (nhân với $1-w_ie$), rồi **ghi** (cộng $w_ia$). $w_i$ cho biết ô này được trỏ tới mạnh cỡ nào.

**Vì sao.** Chỉ cộng thì cái cũ và cái mới chồng lên nhau. Phải xóa trước mới sửa được. Vector $e$ cho phép xóa riêng từng chiều, giữ các chiều khác.

**Ví dụ.** Ô cũ $(4,2)$, trỏ một nửa $w=0{,}5$, xóa hết $e=(1,1)$, ghi $a=(10,0)$: $(4\cdot0{,}5+5;\ 2\cdot0{,}5+0)=(7,1)$. Ô không được trỏ, $w=0$: giữ nguyên $(4,2)$.
::endmath::

$\beta$ là độ sắc, $e$ là vector xóa, $a$ là vector ghi. Bản gốc còn dịch địa chỉ sang ô bên cạnh, để chép chuỗi theo thứ tự.

**Tính tay:** ô cũ $(4,2)$, $w=1$, $e=(1,0)$, $a=(9,0)$: ô mới $(9,2)$. Chỉ chiều thứ nhất bị ghi đè. Với $w=0.5$: $(4\cdot0.5+4.5,\ 2)=(6.5,2)$: địa chỉ mờ thì ghi cũng nhòe.

```python
import numpy as np
def address(M, k, beta): s = M @ k / (np.linalg.norm(M, axis=1) * np.linalg.norm(k) + 1e-9); w = np.exp(beta * s); return w / w.sum()
def write(M, w, erase, add): return M * (1 - np.outer(w, erase)) + np.outer(w, add)
# Each row = [4 numbers of key | 1 number of value]
keys = np.eye(4); M = np.hstack([keys, [[4.], [7.], [1.], [3.]]])
only_value = np.array([0, 0, 0, 0, 1.])
for beta in [2, 10, 50]:
    w = address(M[:, :4], keys[1], beta); new = write(M, w, only_value, 9 * only_value)
    print(f"beta {beta:2d}: address {w.round(2)}  read {w @ M[:, 4]:5.2f} (true 7)  after writing 9: {new[:, 4].round(2)}")
```

Địa chỉ mềm thì khả vi nhưng làm nhòe ô bên cạnh; địa chỉ sắc thì sạch nhưng gradient ít. Đây là quy tắc "xóa rồi ghi" sau này quay lại trong DeltaNet và KDA ([[tuyen-tinh]]). Các mạng này khó huấn luyện nên thua Transformer, nhưng **bảng nhớ với địa chỉ theo nội dung** chính là attention.

## Mang quá khứ sang đoạn sau (2019–2024)

| Cách | Giữ gì | Nhìn xa bao nhiêu |
|---|---|---|
| **Transformer-XL** | trạng thái ẩn của $m$ token trước, không lan gradient về | $L\cdot m$ |
| **Compressive Transformer** | như trên, phần cũ hơn nén $c$ lần | $L(m+c\,m_c)$ |
| **RMT** (Recurrent Memory) | vài token nhớ đặt ở đầu và cuối mỗi đoạn | không giới hạn, nhưng mất dần |
| **Landmark** | mọi khối cũ, mỗi khối một token mốc để chọn | cả chuỗi |
| **InfLLM** | khối cũ nằm ở RAM, lấy về khi cần; không huấn luyện lại | cả chuỗi |
| **Infini-attention** | cửa sổ + một ma trận nhớ tuyến tính, trộn bằng cổng | không giới hạn, dung lượng cố định |

**Tính tay:** 12 lớp, $m=512$: Transformer-XL nhìn xa $12\cdot512=6.144$ token. Thêm $m_c=512$ mục nén, $c=3$: $12(512+1536)=24.576$.

::play reach::

**Infini-attention** giữ mỗi đầu một ma trận $M$ và vector $z$, với $\sigma=\text{ELU}+1$:

$$M\leftarrow M+\sigma(K)^\top V,\quad z\leftarrow z+\sum_t\sigma(K_t),\qquad A_{\text{nhớ}}=\frac{\sigma(Q)M}{\sigma(Q)z},\qquad A=g\,A_{\text{nhớ}}+(1-g)A_{\text{cửa sổ}}$$

::math::
**Nghĩa.** $M$ cộng dồn các cặp khóa–giá trị, $z$ cộng dồn riêng các khóa. Đọc là lấy $M$ chia cho $z$. $g$ là cổng, chọn nghe trí nhớ xa hay cửa sổ gần.

**Vì sao.** Giá trị cộng mãi thì phình ra; chia cho tổng khóa để trở lại thành **trung bình có trọng số**, đúng vai trò mẫu số của softmax.

**Ví dụ.** Dùng số đơn: ghi khóa 1 với giá trị 4, khóa 3 với giá trị 8. $M=1\cdot4+3\cdot8=28$, $z=4$. Đọc: $28/4=7$. Cửa sổ gần trả 3, $g=0{,}25$: kết quả $0{,}25\cdot7+0{,}75\cdot3=4$.
::endmath::

> **Bẫy:** đọc kết quả bộ nhớ cố định với sự nghi ngờ. Nhóm Hugging Face thử tái lập Infini-attention và gọi đó là [một thí nghiệm thất bại](https://huggingface.co/blog/infini-attention). Demo "tìm mật khẩu ở token thứ một triệu" chỉ cần nhớ **một** điều; ngữ cảnh thật chứa hàng nghìn điều.

## Đo: bộ nhớ nào nhớ được gì?

Chèn 600 cặp khóa–giá trị, hỏi lại từng cặp. So ba cách: cửa sổ, ma trận cố định, và kho khối có mốc.

```python
rng = np.random.default_rng(0); n, d, block = 600, 64, 20
K = rng.normal(size=(n, d)); K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.integers(0, 50, n); E = rng.normal(size=(50, d)); E /= np.linalg.norm(E, axis=1, keepdims=True)   # 50 possible answers
M = np.zeros((d, d))
for k, v in zip(K, V): M += np.outer(k, E[v] - M.T @ k)                       # fixed d x d state, delta rule
marks = np.array([K[i:i + block].sum(0) for i in range(0, n, block)])          # one landmark per block
def ask(i):
    q = K[i] + .05 * rng.normal(size=d)                                        # noisy question
    window = V[n - 100 + np.argmax(K[-100:] @ q)]
    state = np.argmax(E @ (M.T @ q))
    top = np.argsort(-(marks @ q))[:4]; idx = np.concatenate([np.arange(b * block, (b + 1) * block) for b in top])
    return [window == V[i], state == V[i], V[idx[np.argmax(K[idx] @ q)]] == V[i]]
hits = np.array([ask(i) for i in range(n)])
print("facts back   window(100)   fixed 64x64 state   blocks + landmarks (read 80)")
for a, b in [(0, 30), (30, 100), (100, 300), (300, 600)]:
    print(f"{a:3d}-{b:<3d}    " + "   ".join(f"{x:14.0%}" for x in hits[n - b:n - a].mean(0)))
```

- **Cửa sổ**: hoàn hảo rồi rơi thẳng về mức đoán bừa.
- **Trạng thái cố định**: nhớ tốt cái mới, nhòe dần cái cũ. Khoảng $d$ cặp là chạm dung lượng; không mẹo nào vượt được giới hạn thông tin.
- **Kho khối**: độ xa không quan trọng, nhưng bộ nhớ tăng theo chuỗi, và với một mốc cho 20 cặp thì khoảng một phần ba số lần **chọn nhầm khối**. Lỗi ở đây giống hệt lỗi của tìm kiếm trong RAG.

Đó là lý do các mô hình lai 2026 ghép trạng thái cố định với một ít lớp attention thật.

## Nén prompt: bỏ bớt trước khi đọc

Thay vì đổi mô hình, làm ngắn đầu vào.

| Loại | Đại diện | Cách |
|---|---|---|
| Bỏ token | **LLMLingua**, Selective Context | model nhỏ đo độ bất ngờ; bỏ token dễ đoán |
| Học bỏ | LLMLingua-2 | phân loại từng token giữ hay bỏ |
| Viết tóm tắt | RECOMP, nén lịch sử agent | sinh hoặc trích câu cần cho câu hỏi |
| Nén vào vector | **Gist token**, AutoCompressor | học vài token ảo thay cho cả đoạn |

```python
from collections import Counter
lm = ("the shop is open on the first day of the week and the price of the item is on the page . "
      "you can return the item to the shop . the delivery is free on the order . ").split() * 20
uni, big = Counter(lm), Counter(zip(lm, lm[1:]))
def surprise(prev, w): return -np.log2(.7 * big[prev, w] / max(uni[prev], 1) + .3 * (uni[w] + .1) / (len(lm) + 100))
doc = "the refund of the item is paid within 14 days of the delivery . the shop is closed on sunday . express delivery costs 9 euros".split()
s = np.array([surprise(a, b) for a, b in zip(["."] + doc, doc)])
for keep in [.7, .5, .35]:
    cut = np.sort(s)[::-1][int(keep * len(doc)) - 1]; print(f"keep {keep:.0%}:", " ".join(w for w, x in zip(doc, s) if x >= cut))
```

Từ dễ đoán ("of the item is") rơi trước, con số và từ hiếm ở lại: đọc vẫn hiểu. Nhưng xem các dòng cuối: khi cắt mạnh, "of the delivery" biến mất, vậy 14 ngày tính từ khi nào? Từ phủ định ("không", "trừ khi") thường dễ đoán theo thống kê nhưng đổi hẳn nghĩa, nên hãy luôn đo bằng câu hỏi thật.

**Khi nào nên nén?** Phần thay đổi mỗi lần gọi, dài, và nhiều nước. Phần cố định thì **prompt cache** rẻ hơn và không mất gì ([[kv-cache]]); nén khác đi mỗi lần còn làm hỏng cache.

## Chọn thế nào

| Nhu cầu | Chọn |
|---|---|
| Tra chính xác một điều ở xa | attention thưa, RAG |
| Nắm mạch chung của chuỗi rất dài | trạng thái cố định, mô hình lai |
| Nhớ qua nhiều phiên | bộ nhớ ngoài dạng chữ ([[harness]]) |
| Giảm tiền ngay hôm nay | cache trước, nén sau |

```quiz
Q: NTM ghi vào bộ nhớ bằng hai thao tác nào?
A: Xóa theo vector e rồi cộng vector a, cả hai nhân với trọng số địa chỉ w của từng ô.
Q: Vì sao ma trận nhớ kích thước cố định không thể nhớ mọi thứ?
A: Dung lượng khoảng d cặp với ma trận d×d; quá số đó các cặp đè lên nhau và cái cũ nhòe đi.
Q: Vì sao thử nghiệm "tìm một mật khẩu trong 1 triệu token" chưa chứng minh trí nhớ dài tốt?
A: Nó chỉ cần nhớ một điều nổi bật; công việc thật cần nhớ rất nhiều điều và quan hệ giữa chúng.
Q: Khi nào prompt cache tốt hơn nén prompt?
A: Khi phần dài là cố định giữa các lần gọi: cache rẻ mà không mất thông tin, còn nén thay đổi mỗi lần sẽ làm hỏng cache.
```
