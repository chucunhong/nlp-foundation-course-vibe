---
id: luong-tu
title: Lượng tử hóa: GPTQ, AWQ, GGUF, FP8, TurboQuant và nén model
part: 6
level: 2
minutes: 50
prereq: kv-cache
---
Giảm từ 16 bit xuống 4 bit làm model nhỏ 4 lần, **và nhanh hơn** vì tốc độ sinh do băng thông bộ nhớ quyết định.

## Cơ bản: tỉ lệ và điểm 0

$$q=\text{clip}\Big(\text{round}\big(\tfrac xs\big)+z\Big),\qquad \hat x=s(q-z)$$

::math::
**Nghĩa.** $s$ là khoảng cách giữa hai vạch của cây thước, $z$ là vạch ứng với số 0. Chia cho $s$ rồi làm tròn (round) là tìm vạch gần nhất; clip là chặn khi vượt hai đầu thước. Công thức sau đọc ngược từ vạch ra số.

**Vì sao.** Số nguyên $b$ bit chỉ có $2^b$ giá trị, nên phải trải chúng đều lên khoảng cần dùng. Sai số làm tròn nhiều nhất là $s/2$: thước càng dài (có ngoại lệ) thì vạch càng thưa, sai càng nhiều.

**Ví dụ.** 8 bit cho khoảng 0 đến 5,1: $s=5{,}1/255=0{,}02$, $z=0$. Số 1,234: $1{,}234/0{,}02=61{,}7$, làm tròn 62, đọc lại $62\cdot0{,}02=1{,}24$. Sai 0,006, nhỏ hơn $s/2=0{,}01$.
::endmath::

Đối xứng: $z=0$, $s=\max|x|/(2^{b-1}-1)$. Bất đối xứng dùng cả min và max.

::math::
**Nghĩa.** $b$ bit cho $2^b$ mức. Bản đối xứng dùng các mức từ $-(2^{b-1}-1)$ tới $2^{b-1}-1$. $s$ là độ rộng một nấc, chọn sao cho số lớn nhất rơi đúng nấc cuối.

**Vì sao.** Trọng số thường cân quanh 0, nên đặt 0 ở giữa là hợp lý và khỏi phải lưu $z$; phép nhân ma trận cũng nhanh hơn. Dữ liệu lệch một phía (như sau ReLU) thì bản này phí một nửa số nấc, khi đó dùng bất đối xứng.

**Ví dụ.** 8 bit: nấc cuối là $2^7-1=127$. Số lớn nhất 2,54 thì $s=2{,}54/127=0{,}02$. Trọng số $-1$ được lưu thành $-50$.
::endmath::

**Tính tay, 4 bit đối xứng** (mức −7..7): $x=(0.7,-0.33,0.02)$: $s=0.1$, $q=(7,-3,0)$, $\hat x=(0.7,-0.3,0)$. Nếu có thêm một ngoại lệ 7,0 thì $s=1$ và cả ba thành $(1,0,0)$: **ngoại lệ phá hỏng mọi thứ**. Gần như mọi phương pháp dưới đây là cách sống chung với ngoại lệ.

::play quant::

```python
import numpy as np
rng = np.random.default_rng(0)
def quant(x, bits=4, group=None):
    y = x.reshape(-1, group or x.size); s = np.abs(y).max(1, keepdims=True) / (2 ** (bits - 1) - 1)
    return (np.round(y / s) * s).reshape(x.shape)
print(quant(np.array([.7, -.33, .02])), quant(np.array([.7, -.33, .02, 7.])))
W = rng.normal(size=(64, 4096)); W[:, 17] *= 25                                      # one outlier channel, as in real LLMs
rel = lambda a: ((a - W) ** 2).mean() / W[:, :16].var()
for name, q in {"per tensor": quant(W), "per row": quant(W, group=4096), "groups of 128": quant(W, group=128), "groups of 32": quant(W, group=32), "8-bit per row": quant(W, 8, 4096)}.items(): print(f"{name:15s} error {rel(q):.4f}")
```

## Sau huấn luyện (PTQ)

| Tên | Ý chính |
|---|---|
| **LLM.int8()** | tách kênh ngoại lệ ra giữ ở 16 bit |
| **SmoothQuant** | chuyển ngoại lệ từ activation sang trọng số bằng hệ số tỉ lệ |
| **GPTQ** | lượng tử từng cột, **sửa bù** các cột còn lại theo Hessian |
| **AWQ** | giữ chính xác các kênh quan trọng (activation lớn) |
| GGUF k-quants, imatrix | định dạng của llama.cpp, trộn nhiều mức bit |
| **QuaRot, SpinQuant** | **xoay** trọng số để ngoại lệ tan đều ra |
| AQLM, QuIP# | bảng mã nhiều chiều; tốt ở 2 bit |
| VPTQ | bảng mã vector tối ưu theo thông tin bậc hai; nhắm mức 2 bit |
| AutoRound (SignRound) | **học** làm tròn lên hay xuống bằng dấu gradient, khoảng 200 bước |
| HIGGS | xoay Hadamard rồi dùng lưới tối ưu MSE; không cần dữ liệu hiệu chỉnh |
| HQQ, bitsandbytes NF4 | nhanh, không cần dữ liệu hiệu chỉnh |
| FP8, MXFP4, NVFP4 | số thực ít bit chuẩn phần cứng; gpt-oss phát hành ở MXFP4 |

**GPTQ trong một câu:** làm tròn một cột gây sai số ở đầu ra; hãy chỉnh các cột chưa làm tròn để triệt tiêu sai số đó.

```python
def gptq(W, X, bits=4, damp=.01):
    """W: (out, in), X: calibration inputs (n, in). Quantize column by column, compensating with the Hessian."""
    W = W.copy(); H = X.T @ X / len(X); H += damp * np.trace(H) / len(H) * np.eye(len(H)); Hinv = np.linalg.inv(H)
    s = np.abs(W).max(1) / (2 ** (bits - 1) - 1); Q = np.zeros_like(W)
    for j in range(W.shape[1]):
        Q[:, j] = np.clip(np.round(W[:, j] / s), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s
        W[:, j+1:] -= np.outer(W[:, j] - Q[:, j], Hinv[j, j+1:] / Hinv[j, j])
        Hinv[j+1:, j+1:] -= np.outer(Hinv[j+1:, j], Hinv[j, j+1:]) / Hinv[j, j]        # drop column j from the problem
    return Q
W2 = rng.normal(size=(32, 64)); X = rng.normal(size=(2000, 8)) @ rng.normal(size=(8, 64)) + .1 * rng.normal(size=(2000, 64))   # correlated inputs
err = lambda Q: ((X @ (Q - W2).T) ** 2).mean() / ((X @ W2.T) ** 2).mean()
for b in (3, 4): print(f"{b}-bit output error: rounding {err(quant(W2, b, 64)):.5f}, GPTQ {err(gptq(W2, X, b)):.5f}")
```

## Xoay ngẫu nhiên và TurboQuant

Nhân vector với ma trận trực giao ngẫu nhiên: ngoại lệ dàn đều lên mọi chiều, tích vô hướng **không đổi**. Sau khi xoay, mỗi tọa độ có phân phối biết trước nên dùng một bộ mức cố định, không cần dữ liệu hiệu chỉnh. **TurboQuant** (Google) làm vậy cho KV cache và tìm kiếm vector, thêm 1 bit cho phần dư để ước lượng tích vô hướng không thiên lệch. **RaBitQ** cùng họ, dùng trong tìm kiếm vector ([[ann]]).

```python
d = 256; R = np.linalg.qr(rng.normal(size=(d, d)))[0]
K = rng.normal(size=(500, d)); K[:, 3] *= 30; q = rng.normal(size=d)
direct = quant(K, 4, d) @ q; rotated = quant(K @ R, 4, d) @ (q @ R); true = K @ q
print("inner-product rmse  direct:", np.sqrt(((direct - true) ** 2).mean()).round(2), " rotated:", np.sqrt(((rotated - true) ** 2).mean()).round(2))
```

## Khi huấn luyện (QAT)

Làm tròn ở lượt đi, gradient đi thẳng qua (**straight-through estimator**). Gemma 3 QAT, Kimi K2 Thinking (INT4). **BitNet b1.58**: trọng số chỉ có −1, 0, 1.

::more Chữa lành sau khi nén::

**Chữa lành sau khi nén** (healing). Khi model đã bị **cắt cấu trúc** rồi mới lượng tử hóa, dùng ai làm thầy? QAT tiếp tục học trên nhãn; chưng cất thường lấy bản 16 bit của chính model đã cắt làm thầy, nên không thể vượt bản đó. [Quantization-Aware Healing](https://huggingface.co/blog/MultiverseComputingCAI/quantization-aware-healing) (2026) lấy thẳng **model gốc trước khi cắt**: phân phối đầu ra không phụ thuộc kiến trúc, nên thầy 120B dạy được trò 60B chạy 4 bit. Theo tác giả, bản 4 bit hơn chính bản 16 bit của nó ở 7 trên 9 bài đo. Nhớ rằng nó hơn vì được **học thêm một lượt**, không phải vì 4 bit tốt hơn 16 bit.

::end::

## Các cách nén khác

- **Tỉa (pruning)**: theo độ lớn, **SparseGPT**, **Wanda**; tỉa cấu trúc (bỏ đầu, lớp, chuyên gia: Minitron, REAP).
- **Vé số trúng thưởng** (lottery ticket, 2018): trong mạng lớn khởi tạo ngẫu nhiên có mạng con thưa mà huấn luyện riêng, từ **đúng** trọng số ban đầu của nó, vẫn đạt độ chính xác tương đương. Giải thích một phần vì sao mạng thừa tham số dễ học và tỉa được nhiều; nhưng muốn tìm vé vẫn phải huấn luyện mạng lớn trước.
- **Chưng cất** ([[chung-cat]]), phân rã hạng thấp.

## Chọn thế nào

8 bit gần như không mất gì. 4 bit theo nhóm là điểm ngọt. Dưới 4 bit phải kiểm tra kỹ, nhất là toán, code, đa ngữ: **đo trên bài toán của bạn**, vì perplexity che giấu lỗi. Cùng bộ nhớ thì model lớn 4 bit thường hơn model nhỏ 16 bit.

```quiz
Q: Vì sao lượng tử hóa theo nhóm nhỏ tốt hơn cả ma trận?
A: Ngoại lệ chỉ làm hỏng thang đo của nhóm chứa nó.
Q: GPTQ khác làm tròn thường ở điểm nào?
A: Sau khi làm tròn một cột, nó chỉnh các cột còn lại theo Hessian của đầu vào để bù sai số đầu ra.
Q: Vì sao xoay trực giao hữu ích và an toàn?
A: Nó dàn đều ngoại lệ nhưng giữ nguyên tích vô hướng, nên kết quả về lý thuyết không đổi.
Q: Vì sao 4 bit thường làm sinh chữ nhanh hơn dù phải giải nén?
A: Decode nghẽn ở việc đọc trọng số từ bộ nhớ; ít byte hơn thì đọc nhanh hơn.
```
