---
id: phan-tan
title: Huấn luyện phân tán: DP, ZeRO, TP, PP
part: 5
level: 3
minutes: 35
prereq: pretrain
---
Model 70 tỷ tham số cần bao nhiêu bộ nhớ để huấn luyện? Trọng số chỉ là phần nhỏ.

**Tính tay:** với AdamW ở độ chính xác hỗn hợp, mỗi tham số cần: trọng số bf16 2 byte + gradient 2 + bản gốc fp32 4 + $m$ 4 + $v$ 4 = **16 byte**. 70 tỷ × 16 = 1.120 GB, chưa kể activation. Một GPU 80 GB không thể chứa nổi, nên phải chia.

## Bốn cách chia

| Cách | Chia gì | Truyền gì | Dùng khi |
|---|---|---|---|
| **Data parallel** (DDP) | lô dữ liệu | gradient (all-reduce) | model vừa một GPU |
| **ZeRO / FSDP** | trạng thái tối ưu, gradient, trọng số | gom trọng số khi cần | model hơi lớn |
| **Tensor parallel** | từng ma trận | activation, trong mỗi lớp | trong một máy có NVLink |
| **Pipeline parallel** | các lớp theo tầng | activation giữa tầng | giữa các máy |

Thêm **sequence parallel** (Ring Attention, Ulysses) chia theo chiều dài, và **expert parallel** cho MoE. Model lớn dùng kết hợp ("3D parallelism").

::play memory::

## Tensor parallel là đại số ma trận

Tích $XW$ có thể chia theo **cột** của $W$ (mỗi GPU ra một phần đầu ra, ghép lại) hoặc theo **hàng** (mỗi GPU nhận một phần đầu vào, cộng lại). FFN chia cột ở ma trận đầu, chia hàng ở ma trận sau: giữa hai phép không cần truyền gì, chỉ một all-reduce ở cuối.

```python
import numpy as np
rng = np.random.default_rng(0); G = 4                                    # four simulated GPUs
X, W1, W2 = rng.normal(size=(8, 32)), rng.normal(size=(32, 64)), rng.normal(size=(64, 32))
single = np.maximum(X @ W1, 0) @ W2
cols, rows = np.split(W1, G, axis=1), np.split(W2, G, axis=0)
parts = [np.maximum(X @ c, 0) @ r for c, r in zip(cols, rows)]           # each GPU works alone
print("tensor parallel exact:", np.allclose(sum(parts), single))         # one all-reduce at the end

def ring_allreduce(vectors):
    """Each GPU only talks to its neighbour; returns the results and the numbers sent per GPU."""
    n = len(vectors); chunks = [np.array_split(v.copy(), n) for v in vectors]; sent = 0
    for phase in (0, 1):                                                 # 0: reduce-scatter, 1: all-gather
        for s in range(n - 1):
            msgs = [((g - s + phase) % n, chunks[g][(g - s + phase) % n].copy()) for g in range(n)]
            for g, (i, m) in enumerate(msgs):
                if phase == 0: chunks[(g + 1) % n][i] += m
                else: chunks[(g + 1) % n][i] = m
            sent += len(msgs[0][1])
    return [np.concatenate(c) for c in chunks], sent
v = [rng.normal(size=1000) for _ in range(G)]; out, sent = ring_allreduce(v)
assert all(np.allclose(o, sum(v)) for o in out); print(f"ring all-reduce: {sent} numbers sent per GPU for a vector of 1000 (theory 2(n-1)/n = {2*(G-1)/G*1000:.0f})")
```

Vòng tròn gửi khoảng $2\times$ kích thước gradient mỗi GPU, **không phụ thuộc số GPU**. Đó là lý do nó được dùng khắp nơi.

## ZeRO theo giai đoạn

- **ZeRO-1**: chia $m,v$ và bản fp32.
- **ZeRO-2**: chia thêm gradient.
- **ZeRO-3 / FSDP**: chia cả trọng số; gom lại từng lớp khi tính.

```python
def per_gpu(params, n, stage):                                           # bytes per parameter: weights 2, grads 2, optimizer 12
    w, g, o = 2, 2, 12
    return params * (w / (n if stage >= 3 else 1) + g / (n if stage >= 2 else 1) + o / (n if stage >= 1 else 1)) / 1e9
for s in range(4): print(f"70B on 64 GPUs, ZeRO-{s}: {per_gpu(70e9, 64, s):7.1f} GB per GPU before activations")
```

## Tiết kiệm bộ nhớ activation

- **Gradient checkpointing**: chỉ lưu activation ở vài mốc, tính lại khi lan ngược. Thêm khoảng 30% phép tính.
- **Gradient accumulation**: cộng gradient nhiều lô nhỏ rồi mới cập nhật.
- **FlashAttention**, **offload** xuống RAM.

## fp16, bf16 và loss scaling

Cả hai đều 16 bit nhưng chia khác nhau: **fp16** có 5 bit mũ và 10 bit phần lẻ (chính xác hơn, dải hẹp: khoảng $6\cdot10^{-8}$ tới $65504$); **bf16** có 8 bit mũ và 7 bit phần lẻ (thô hơn, dải bằng fp32). Gradient nhỏ hơn $6\cdot10^{-8}$ thành **0** trong fp16. **Loss scaling**: nhân loss với $S$ (ví dụ $2^{16}$) trước khi lan ngược, chia lại trước khi cập nhật. Bản động: gradient tràn số thì bỏ bước đó và giảm $S$ một nửa; ổn định lâu thì gấp đôi. bf16 hầu như không cần, nên thay fp16 trong huấn luyện.

```python
import numpy as np
g = np.array([3e-9, 2e-6, .5]); S = 2. ** 16
print("fp16 directly   :", g.astype(np.float16)); print("scaled, unscaled:", (g * S).astype(np.float16).astype(np.float32) / S)
with np.errstate(over="ignore"): print("too much scaling:", (np.array([.5, 3.]) * S).astype(np.float16), "-> skip this step and halve S")
print("1 + 0.0004 in fp16 =", np.float16(1) + np.float16(.0004), " (small updates vanish: keep an fp32 master copy)")
```

## Phần cứng và lỗi

NVLink trong máy nhanh hơn mạng giữa các máy khoảng một bậc, nên TP để trong máy, PP và DP ra ngoài. Cụm 10.000 GPU hỏng phần cứng gần như mỗi ngày: cần lưu checkpoint thường xuyên và tự khởi động lại. **DiLoCo** cho phép các cụm xa nhau chỉ đồng bộ sau hàng trăm bước.

**Công cụ:** PyTorch FSDP2, DeepSpeed, Megatron-LM, TorchTitan, Nanotron, JAX/MaxText.

```quiz
Q: Huấn luyện bằng AdamW hỗn hợp cần khoảng bao nhiêu byte mỗi tham số, gồm những gì?
A: 16: trọng số 2, gradient 2, bản fp32 4, $m$ 4, $v$ 4. Chưa tính activation.
Q: Vì sao FFN chia cột ở ma trận đầu và hàng ở ma trận sau?
A: Đầu ra của phần thứ nhất trên mỗi GPU chính là đầu vào phần thứ hai cần, nên chỉ phải truyền một lần ở cuối.
Q: ZeRO-3 khác ZeRO-2 ở đâu?
A: ZeRO-3 chia cả trọng số và gom lại khi tính từng lớp; ZeRO-2 mỗi GPU vẫn giữ đủ trọng số.
Q: Gradient checkpointing đánh đổi gì?
A: Tính lại một phần lượt đi xuôi để không phải lưu mọi activation.
```
