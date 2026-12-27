---
id: da-phuong-thuc
title: Đa phương thức: ViT, CLIP, VLM, giọng nói và omni
part: 4
level: 2
minutes: 40
prereq: ho-model
---
Transformer không quan tâm token là chữ hay mảnh ảnh. Vấn đề chỉ là **biến mọi thứ thành token** và **đưa về cùng không gian**.

## Ảnh thành token: ViT

Cắt ảnh 224×224 thành ô 16×16: $14\times14=196$ "từ", mỗi từ là $16\cdot16\cdot3=768$ số, chiếu tuyến tính, thêm vị trí, đưa vào encoder.

```python
import numpy as np
rng = np.random.default_rng(0)
def patchify(img, p):
    H, W, C = img.shape; return img.reshape(H // p, p, W // p, p, C).swapaxes(1, 2).reshape(-1, p * p * C)
print(patchify(rng.random((224, 224, 3)), 16).shape)
for size in (224, 448, 1024): print(f"{size}px, patch 14, 2x2 merge -> {(size // 14 // 2) ** 2} visual tokens")
```

## CLIP: học từ cặp ảnh–chú thích

Hai encoder, một cho ảnh, một cho chữ. Trong lô $N$ cặp, kéo cặp đúng lại gần, đẩy $N^2-N$ cặp sai ra xa (**InfoNCE** đối xứng). Phân loại không cần huấn luyện: so ảnh với câu "ảnh một con {nhãn}".

**SigLIP** thay softmax bằng sigmoid từng cặp, không cần nhìn cả lô nên dễ mở rộng.

::play contrastive::

```python
def clip_loss(I, T, temp=.07):
    I, T = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (I, T)); S = I @ T.T / temp
    nll = lambda S: -(np.diag(S) - np.logaddexp.reduce(S, axis=1)).mean()
    return (nll(S) + nll(S.T)) / 2
def siglip_loss(I, T, t=10., b=-10.):
    I, T = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (I, T)); z = 2 * np.eye(len(I)) - 1
    return np.logaddexp(0, -z * (t * I @ T.T + b)).sum() / len(I)
T = rng.normal(size=(8, 32))
for noise in (0.1, 1, 10): I = T + noise * rng.normal(size=T.shape); print(f"noise {noise:4}: CLIP {clip_loss(I, T):.3f}  SigLIP {siglip_loss(I, T):.3f}")
print("chance level for CLIP: ln 8 =", round(np.log(8), 3))
```

## Mô hình ngôn ngữ biết nhìn (VLM)

| Cách nối | Ví dụ | Ý chính |
|---|---|---|
| Lớp chiếu | **LLaVA** (2023) | ViT → MLP → đặt token ảnh vào trước chữ. Đơn giản và thắng thế |
| Cross-attention | Flamingo, Llama 3.2 Vision | LLM chèn lớp nhìn sang ảnh |
| Bộ gom truy vấn | BLIP-2 (Q-Former) | nén ảnh thành số token cố định |
| Hợp nhất sớm | Chameleon, Llama 4, Gemini | ảnh và chữ chung một mô hình từ đầu |
| Không encoder | Fuyu, EVE | mảnh ảnh đi thẳng vào LLM |

**Kỹ thuật kèm theo:** độ phân giải động (Qwen2-VL), cắt ô (tiling), gộp token 2×2, **M-RoPE** cho thời gian–cao–rộng, **DeepStack** (đưa đặc trưng nhiều tầng của ViT vào nhiều lớp LLM).

::more Chỉ đúng chỗ trong ảnh::

Robot cầm cốc, agent bấm nút, model đếm đồ vật: đều cần **chỉ vào một điểm**. Có ba cách để model nói ra vị trí:

| Cách | Model viết ra | Điểm yếu |
|---|---|---|
| Tọa độ bằng chữ | `x="41.5" y="63.2"` | phải thuộc một hệ tọa độ; nhiều token; dễ lệch ở ảnh nét cao |
| Token theo ô | mỗi ô tọa độ một token riêng | vẫn phải học thuộc hệ tọa độ |
| **Chọn ngay token ảnh** (MolmoPoint, 2026) | 3 token: mảnh → mảnh con → vị trí | cần sửa kiến trúc |

[MolmoPoint](https://allenai.org/blog/molmopoint) dùng chính phép attention: token `<PATCH>` làm câu truy vấn, các mảnh ảnh làm khóa, mảnh có điểm cao nhất được chọn; rồi phóng to và lặp lại. Mỗi điểm tốn 3 token thay vì 8. Có thêm lựa chọn "hết điểm rồi" để model biết dừng khi đếm.

```python
import numpy as np
rng = np.random.default_rng(0)
def point(size, patch=32, sub=8, cell=2, d=32):              # an image of size x size pixels with 6 small objects, asked for the first one
    names = rng.normal(size=(6, d)); img = .3 * rng.normal(size=(size, size, d)); at = rng.integers(8, size - 8, size=(6, 2))
    for n, (y, x) in zip(names, at): img[y - 2:y + 3, x - 2:x + 3] += n
    q, corner, block = names[0], np.zeros(2, int), img
    for step in (patch, sub, cell):                          # <PATCH>, <SUBPATCH>, <LOCATION>: attend, zoom in, repeat
        m = block.shape[0] // step; f = block[:m * step, :m * step].reshape(m, step, m, step, d).mean((1, 3))
        y, x = np.unravel_index((f @ q).argmax(), (m, m)); corner = corner + step * np.array([y, x])
        block = block[y * step:(y + 1) * step, x * step:(x + 1) * step]
    return np.abs(corner + cell / 2 - at[0] - .5).max(), (size // patch) ** 2 + (patch // sub) ** 2 + (sub // cell) ** 2
for size in (64, 128, 256):
    r = [point(size) for _ in range(20)]; e = np.array([a for a, _ in r])
    print(f"{size}x{size}: within 4 pixels {np.mean(e <= 4):.0%}, places compared {r[0][1]} instead of {size * size}")
```

[Molmo 3](https://allenai.org/blog/molmo3) (12/2026) dùng cùng ý đó để tô cả vùng vật thể (**token mặt nạ**), và thêm một xác suất "vật này có trong ảnh hay không" để model dám trả lời là không tìm thấy.

::end::

## Đọc tài liệu

Hóa đơn, biểu mẫu, bài báo: nghĩa nằm cả ở **vị trí** của chữ. Ba thế hệ:

1. **OCR + bố cục**: LayoutLM (2019) cộng tọa độ khung chữ vào embedding như một loại mã hóa vị trí 2 chiều.
2. **Bỏ OCR**: Donut (2021), Pix2Struct đọc thẳng ảnh và sinh ra JSON hoặc Markdown.
3. **VLM lớn**: ảnh trang độ phân giải cao vào, văn bản có cấu trúc ra. Tiện nhất, nhưng có thể **bịa ra con số trông hợp lý**, lỗi mà OCR cũ ít gặp.

Với số liệu quan trọng: so kết quả với một bộ OCR độc lập, và kiểm bằng quy tắc (tổng các dòng phải bằng dòng tổng).

## Giọng nói

- **CTC, RNN-T** ([[seq2seq]]); **wav2vec 2.0, HuBERT**: tự giám sát trên âm thanh.
- **Whisper**: phổ mel → encoder–decoder; 30 giây âm thanh thành 1.500 khung.
- **Codec nơ-ron** (SoundStream, EnCodec, Mimi): biến âm thanh thành token rời rạc bằng **residual vector quantization**. Nhờ đó LLM "nói" được: VALL-E, Moshi.
- **Omni**: nghe, nhìn, nói trong một mô hình (GPT-4o, Qwen-Omni với kiến trúc Thinker–Talker).

```python
def rvq(x, books):
    """Residual vector quantization: each codebook encodes what the previous ones missed."""
    r, codes = x.copy(), []
    for B in books:
        i = ((r[:, None] - B[None]) ** 2).sum(-1).argmin(1); codes.append(i); r = r - B[i]
    return np.array(codes), x - r
x = rng.normal(size=(500, 4)); books, r = [], x.copy()
for _ in range(6):
    B = np.vstack([np.zeros(4), r[rng.choice(500, 63, replace=False)]])
    for _ in range(5): a = ((r[:, None] - B[None]) ** 2).sum(-1).argmin(1); B = np.array([r[a == j].mean(0) if j and (a == j).any() else B[j] for j in range(64)])
    books.append(B); r = x - rvq(x, books)[1]; print(f"{len(books)} codebook(s), {6 * len(books)} bits per frame: mse {(r ** 2).mean():.4f}")
```

## Sinh ảnh và mô hình hợp nhất

Khuếch tán tiềm ẩn (Stable Diffusion), **DiT** (Transformer thay U-Net), flow matching. Hợp nhất hiểu và sinh: Transfusion, Show-o, Janus, BAGEL.

## Đánh giá

VQA, MMMU, MathVista, ChartQA, DocVQA, OCRBench; ảo giác hình ảnh: POPE, HallusionBench; video: Video-MME; giọng nói: WER ([[tien-xu-ly]]).

> **Bẫy:** nhiều câu trong benchmark hình ảnh trả lời được mà **không cần nhìn ảnh**. Luôn chạy một lượt bỏ ảnh để so.

```quiz
Q: Ảnh 224×224, ô 16×16 cho bao nhiêu token?
A: $(224/16)^2=196$.
Q: CLIP phân loại ảnh không cần huấn luyện bằng cách nào?
A: Mã hóa mỗi nhãn thành một câu, chọn câu có embedding gần embedding của ảnh nhất.
Q: SigLIP khác CLIP ở hàm loss thế nào?
A: Mỗi cặp ảnh–chữ là một bài phân loại nhị phân bằng sigmoid, thay vì softmax trên cả lô.
Q: Residual vector quantization hoạt động ra sao?
A: Bảng mã đầu lượng tử hóa tín hiệu, mỗi bảng sau lượng tử hóa phần sai số còn lại.
```
