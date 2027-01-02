---
id: sparse-attention
title: Attention thưa: từ Longformer đến DSA, CSA, HCA
part: 4
level: 3
minutes: 50
prereq: attention-hieu-qua
---
Với 1 triệu token, attention đầy đủ là $10^{12}$ cặp mỗi lớp. Nhưng mỗi token thường chỉ cần vài chục token khác. Câu hỏi: **làm sao biết cần token nào mà không phải so với tất cả?**

## Ba thế hệ

**1. Mẫu cố định (2019–2020).** Quyết định trước ai nhìn ai.

| Tên | Mẫu |
|---|---|
| Sparse Transformer | bước nhảy và khối cục bộ |
| Longformer | cửa sổ + vài token toàn cục |
| BigBird | cửa sổ + toàn cục + ngẫu nhiên |
| Reformer | băm LSH: chỉ so token cùng thùng |
| Routing Transformer | phân cụm k-means |

**2. Khối học được (2025).** **NSA** (DeepSeek) và **MoBA** (Moonshot): chia quá khứ thành khối, mỗi query chọn vài khối. Thưa từ lúc huấn luyện, hợp với phần cứng.

**3. Bộ chỉ mục riêng (cuối 2025 → 2026).** **DSA** (DeepSeek-V3.2): một "attention tí hon" rẻ tiền chấm điểm mọi token quá khứ, rồi attention chính chỉ chạy trên top-k. Đây là khuôn mẫu của gần như mọi model lớn năm 2026.

::play sparse::

## DSA: hai bước

$$I_{t,s}=\sum_{h}w_{t,h}\,\text{ReLU}(q^I_{t,h}\cdot k^I_s),\qquad \mathcal S_t=\text{top-}k(I_{t,:}),\qquad \text{attention chỉ trên }\mathcal S_t$$

::math::
**Nghĩa.** $I_{t,s}$ là điểm "token cũ $s$ đáng xem tới đâu" đối với token đang viết $t$. $\mathcal S_t$ là danh sách $k$ token điểm cao nhất. Attention thật chỉ chạy trên danh sách đó.

**Vì sao.** Chấm điểm bằng vector rất nhỏ nên rẻ, dù phải quét hết. Phần đắt chỉ làm trên $k$ token. ReLU bỏ điểm âm, để một đầu "không thích" không xóa mất điều đầu khác cần.

**Ví dụ.** Điểm của 4 token cũ là $(0{,}2;\ 3{,}1;\ 0;\ 1{,}7)$, $k=2$: chỉ xem token 2 và 4. Với 100.000 token và $k=2.000$, phần đắt chỉ còn đụng tới 2%.
::endmath::

Bộ chỉ mục có chiều rất nhỏ và chạy độ chính xác thấp. Nó vẫn quét $O(n)$ mỗi query, nhưng hằng số nhỏ hơn nhiều; phần đắt là $O(k)$.

**Huấn luyện bộ chỉ mục:** top-k không khả vi, nên lúc đầu cho nó bắt chước phân phối attention đầy đủ bằng KL (giai đoạn khởi động), sau đó mới bật thưa.

```python
import numpy as np
rng = np.random.default_rng(0)
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

n, d, k = 512, 64, 32
topic = rng.integers(0, 16, n); K = np.eye(16)[topic] @ rng.normal(size=(16, d)) + .3 * rng.normal(size=(n, d))
V = rng.normal(size=(n, d)); q = K[-1] + .3 * rng.normal(size=d)
full = softmax(K @ q / d ** .5 * 3)

P = np.linalg.svd(K, full_matrices=False)[2][:12].T                  # a cheap 12-dim indexer (here: PCA)
index = (K @ P) @ (q @ P)
sel = np.argsort(-index)[:k]
sparse = np.zeros(n); sparse[sel] = softmax(K[sel] @ q / d ** .5 * 3)
err = lambda a: np.linalg.norm(a @ V - full @ V) / np.linalg.norm(full @ V)
rand = np.zeros(n); r = rng.choice(n, k, replace=False); rand[r] = softmax(K[r] @ q / d ** .5 * 3)
print(f"attention mass covered by top-{k}: {full[sel].sum():.3f}")
print(f"relative output error: indexer {err(sparse):.3f}, random {k} tokens {err(rand):.3f}")
assert err(sparse) < err(rand)
```

## CSA và HCA (DeepSeek-V4, 4/2026)

DSA giảm **tính toán** nhưng vẫn lưu KV của mọi token. V4 giảm luôn **bộ nhớ** bằng cách nén trước rồi mới chọn.

**CSA (Compressed Sparse Attention):** gộp mỗi $m=4$ token thành một mục KV bằng tổng có trọng số học được theo từng chiều:

$$S=\text{softmax}_{\text{theo token}}(Z+B),\qquad C^{\text{comp}}_i=\sum_{j\in\text{khối }i}S_j\odot C_j$$

::math::
**Nghĩa.** Gộp cả khối token thành một mục: một **trung bình có trọng số**. $Z$ là điểm quan trọng model tự chấm, $B$ là phần ưu tiên theo vị trí trong khối, softmax đổi chúng thành tỉ lệ $S$, $\odot$ là nhân từng chiều.

**Vì sao.** Trung bình đều coi chữ "và" ngang với tên riêng. Trọng số học được giữ lại điều đáng giữ. Làm riêng từng chiều vì mỗi chiều có thể cần nhớ một token khác nhau.

**Ví dụ.** Một chiều của 4 token có giá trị $(10,0,2,0)$, trọng số $(0{,}7;0{,}1;0{,}1;0{,}1)$: mục nén bằng 7,2. Trung bình đều chỉ được 3, thông tin chính đã nhạt đi.
::endmath::

rồi áp dụng DSA lên các mục đã nén. (Bản đầy đủ gộp chồng lấn: mỗi mục nhìn cả khối trước nó, tức $2m$ token.)

**HCA (Heavily Compressed Attention):** nén mạnh hơn nhiều ($m'=128$), không chọn lọc: nhìn **toàn bộ** quá khứ ở độ phân giải thấp.

Hai loại xen kẽ nhau: một lớp nhìn kỹ vài chỗ, một lớp nhìn lướt tất cả. Cả hai kèm cửa sổ trượt cho token gần, vì khối chưa đầy thì chưa nén được. Ở mốc 1 triệu token, [báo cáo DeepSeek-V4](https://arxiv.org/abs/2606.19348) nêu KV cache còn khoảng 2% so với GQA 8 đầu ở bf16, và 10% (bản Pro) so với V3.2.

Hai chi tiết hay: mỗi mục nén vừa là **khóa** vừa là **giá trị** (MQA chung KV), và vì giá trị mang RoPE nên đầu ra phải **xoay ngược** lại.

```python
def compress(C, Z, B):
    """C, Z: (n, c). Each group of m rows becomes one row; weights are per channel."""
    m, c = B.shape; g = len(C) // m
    S = Z[:g*m].reshape(g, m, c) + B
    S = np.exp(S - S.max(1, keepdims=True)); S /= S.sum(1, keepdims=True)
    return (S * C[:g*m].reshape(g, m, c)).sum(1)

def cost(n, scheme, m=4, k=1024, mh=128, win=128):
    """(entries stored, entries read by the main attention) per query token"""
    return {"full": (n, n), "DSA": (n, min(2048, n)), "CSA": (n // m + win, min(k, n // m) + win), "HCA": (n // mh + win, n // mh + win)}[scheme]

C, Z = rng.normal(size=(2, 1000, 16)); print("compressed:", C.shape, "->", compress(C, Z, np.zeros((4, 16))).shape)
for n_ctx in (8_000, 1_000_000):
    print(f"context {n_ctx:>9,}:", {s: cost(n_ctx, s) for s in ("full", "DSA", "CSA", "HCA")})
```

## Các biến thể 2026

| Tên | Khác gì |
|---|---|
| **QSA** (Qwen) | chọn khối 4 token, nhưng attention vẫn đọc từng token gốc trong khối |
| MSA, MSA2 (MiniMax) | biến thể thưa của MiniMax; bản 2 dùng KV chung và chỉ mục gộp |
| LSA (LongCat), IndexPool (Hunyuan) | biến thể của DSA |
| **IndexShare / IndexCache** | vài lớp liền nhau dùng chung danh sách top-k, đỡ tính chỉ mục |
| Lightning Attention (MiniMax-01, Ling) | thực ra là attention tuyến tính, xem [[tuyen-tinh]] |

::more Chi phí không biến mất, nó chuyển chỗ::

Attention thưa chỉ tính softmax trên $k$ khóa, nhưng *bộ lập chỉ mục* vẫn chấm **cả $N$ khóa**. [NVIDIA đo](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) (11/2026) cho thấy hai pha bị nghẽn ở hai chỗ khác nhau:

| | Prefill | Decode |
|---|---|---|
| Nghẽn ở | phép tính | **đọc bộ nhớ** (cả kho khóa cho mỗi bước) |
| Thêm đầu **query** (gộp về một điểm) | chậm dần gần tỉ lệ | gần như miễn phí: tăng 16 lần chỉ chậm 2% |
| Thêm đầu **key** | chậm thêm 1,3–1,6 lần (từ 1 lên 8) | chậm 7,6 lần: mỗi đầu là một lượt đọc |
| Kiểm nhiều token nháp cùng lúc | | gần như miễn phí tới khi đầy một khối tính |

Nguyên tắc rút ra, đúng cả ngoài attention: khi nghẽn vì bộ nhớ, hãy **làm nhiều phép tính hơn trên cùng số byte đã đọc** ([[phan-cung]]). Muốn giảm thật thì phải giảm số khóa: nén, chỉ mục nhiều tầng, hoặc dùng chung chỉ mục giữa các lớp.

::end::

## Thưa sau khi huấn luyện

Không đổi mô hình, chỉ bỏ bớt cache khi chạy: **H2O** (giữ token được chú ý nhiều), **StreamingLLM** (token đầu + cửa sổ), **SnapKV**, **PyramidKV**, **Quest**. Dễ áp dụng nhưng có thể bỏ nhầm thứ sau này mới cần.

**Có giới hạn lý thuyết không?** Một kết quả cuối 2026 ([2611.39147](https://arxiv.org/abs/2611.39147)) chứng minh: có một hàm mà Transformer 2 lớp với attention đầy đủ tính đúng 100%, còn attention top-k thưa với số lớp cố định và trạng thái nhỏ thì hầu như chỉ đoán mò. Đây là một hàm dựng riêng để chứng minh; tên bài gợi ý điều này giải thích khoảng cách giữa model mở và đóng, nhưng **bước đó chưa được chứng minh**.

```quiz
Q: DSA vẫn phải chấm điểm mọi token quá khứ. Vậy tiết kiệm ở đâu?
A: Bộ chỉ mục có chiều nhỏ, ít đầu, độ chính xác thấp nên rất rẻ; attention đầy đủ chỉ chạy trên k token.
Q: CSA hơn DSA ở điểm nào?
A: Nén mỗi 4 token thành một mục trước khi chọn, nên giảm cả bộ nhớ KV chứ không chỉ phép tính.
Q: Vì sao V4 xen kẽ CSA và HCA?
A: CSA đọc kỹ một số chỗ được chọn; HCA cho cái nhìn tổng quát độ phân giải thấp trên toàn bộ quá khứ. Hai loại bù nhau.
Q: Vì sao CSA và HCA cần thêm cửa sổ trượt?
A: Token trong khối hiện tại chưa được nén nên không truy cập được qua mục nén; cửa sổ trượt cho thấy chúng, và token gần thường quan trọng nhất.
```
