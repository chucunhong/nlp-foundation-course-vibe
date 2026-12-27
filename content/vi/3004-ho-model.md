---
id: ho-model
title: Ba họ Transformer: BERT, GPT, T5 và hậu duệ
part: 3
level: 2
minutes: 40
prereq: khoi-transformer
---
Cùng một khối, khác **mặt nạ** và **bài tập huấn luyện**, cho ra ba họ mô hình có tính cách rất khác nhau.

## Bảng tổng quan

| | Encoder (BERT) | Decoder (GPT) | Encoder–decoder (T5) |
|---|---|---|---|
| Ai thấy ai | mọi token thấy nhau | chỉ thấy quá khứ | encoder hai chiều, decoder nhân quả + cross |
| Bài tập | điền từ bị che (MLM) | đoán từ kế (CLM) | khôi phục đoạn bị xóa |
| Giỏi | hiểu, tìm kiếm, phân loại | sinh, trò chuyện, mọi thứ qua prompt | dịch, tóm tắt |
| Tín hiệu học | chỉ ~15% token | 100% token | đoạn bị xóa |

::play mask::

## BERT (2018)

Che 15% token: trong số đó 80% thành `[MASK]`, 10% thành từ ngẫu nhiên, 10% giữ nguyên. Vì sao không thay hết bằng `[MASK]`? Vì lúc dùng thật không có `[MASK]`; 20% kia buộc mô hình tạo biểu diễn tốt cho mọi token. BERT còn có bài đoán câu kế tiếp (NSP), sau bị chứng minh là không cần.

```python
import numpy as np
rng = np.random.default_rng(0)
def mlm_mask(ids, vocab, mask_id, p=.15):
    ids = np.array(ids); pick = rng.random(len(ids)) < p
    labels = np.where(pick, ids, -100)                    # -100: this position is ignored by the loss
    r = rng.random(len(ids)); out = ids.copy()
    out[pick & (r < .8)] = mask_id
    rand = pick & (r >= .8) & (r < .9); out[rand] = rng.integers(0, vocab, rand.sum())
    return out, labels

ids = rng.integers(0, 1000, 20000); x, y = mlm_mask(ids, 1000, 1000)
sel = y != -100
print(f"selected {sel.mean():.3f}, of which [MASK] {(x[sel] == 1000).mean():.3f}, unchanged {(x[sel] == ids[sel]).mean():.3f}")

def span_corruption(tokens, spans):                       # T5: replace each span by a sentinel, predict the spans
    src, tgt, i = [], [], 0
    for n, (a, b) in enumerate(spans):
        src += tokens[i:a] + [f"<X{n}>"]; tgt += [f"<X{n}>"] + tokens[a:b]; i = b
    return src + tokens[i:], tgt + [f"<X{len(spans)}>"]
print(*span_corruption("cảm ơn bạn đã mời tôi đến bữa tiệc tuần trước".split(), [(2, 4), (8, 9)]), sep="\n")
```

**Hậu duệ:**

| Tên | Điểm mới |
|---|---|
| RoBERTa | bỏ NSP, nhiều dữ liệu hơn, che động |
| ALBERT | chia sẻ tham số giữa các lớp |
| DistilBERT, TinyBERT, MiniLM | chưng cất cho nhỏ |
| ELECTRA | đoán token nào bị **thay**, học từ 100% token |
| DeBERTa | tách nội dung và vị trí |
| SpanBERT, Longformer, BigBird | che đoạn; attention thưa cho văn bản dài |
| XLM-R, mBERT; **PhoBERT**, ViDeBERTa | đa ngữ; tiếng Việt |
| **ModernBERT** (2024), NeoBERT, mmBERT | BERT với RoPE, SwiGLU, FlashAttention, ngữ cảnh 8k |

## GPT (2018 → nay)

Đoán từ kế trên mọi vị trí cùng lúc. Dòng thời gian:

- **GPT-1** (117M, 2018): pretrain rồi fine-tune.
- **GPT-2** (1,5B, 2019): làm bài không cần fine-tune, chỉ cần viết prompt.
- **GPT-3** (175B, 2020): **học trong ngữ cảnh**: đưa vài ví dụ là làm được.
- **InstructGPT/ChatGPT** (2022): SFT + RLHF ([[can-chinh]]).
- **LLaMA** (2023): công thức mở (RMSNorm, SwiGLU, RoPE) mà gần như mọi model sau đó theo.
- **o1, DeepSeek-R1** (2024–2025): suy luận dài học bằng RL ([[rl-suy-luan]]).

**Vì sao decoder-only thắng?** Học từ mọi token; một định dạng cho mọi bài; KV cache dùng lại được khi trò chuyện nhiều lượt; và hiện tượng học trong ngữ cảnh.

## T5, BART và họ hàng

**T5** (2019): biến mọi bài thành văn bản vào, văn bản ra. **BART**: phá câu theo nhiều cách rồi khôi phục. **UL2**: trộn nhiều kiểu khử nhiễu. **Flan-T5**: tinh chỉnh theo chỉ dẫn. **Whisper** dùng khung này cho giọng nói; **T5Gemma** (2025) ghép encoder vào Gemma.

Các kiểu ở giữa: **prefix LM** (phần đề bài nhìn hai chiều, phần trả lời nhân quả), **XLNet** (hoán vị thứ tự), **FIM** (điền vào giữa, cho code: `<PRE> trước <SUF> sau <MID>`).

> **Thú vị:** cuối 2026 encoder–decoder quay lại dưới dạng mới: DeepSeek-V4.1-Flash là "causal encoder–decoder", nửa đầu tạo KV dùng chung cho mọi lớp nửa sau ([[attention-hieu-qua]]).

## Chọn cái nào?

- Embedding, rerank, phân loại khối lượng lớn: encoder. Nhỏ, nhanh, hai chiều.
- Sinh, đối thoại, agent: decoder-only.
- Biến đổi chuỗi có đầu vào cố định (giọng nói, dịch): encoder–decoder vẫn rất tốt.

```quiz
Q: Vì sao BERT giữ nguyên hoặc thay ngẫu nhiên 20% token được chọn?
A: Để mô hình không chỉ học biểu diễn tốt cho `[MASK]`, thứ không bao giờ có khi dùng thật.
Q: ELECTRA học hiệu quả hơn BERT nhờ đâu?
A: Nó phân loại từng token là thật hay bị thay, nên mọi token đều cho tín hiệu thay vì chỉ 15%.
Q: Nêu hai lý do decoder-only thành mặc định cho LLM.
A: Học từ 100% token, và một định dạng thống nhất cho mọi tác vụ kèm KV cache tái sử dụng được (thêm: học trong ngữ cảnh).
Q: FIM dùng để làm gì?
A: Cho model nhân quả điền vào giữa văn bản, bằng cách đảo thứ tự: trước, sau, rồi mới đến phần giữa.
```
