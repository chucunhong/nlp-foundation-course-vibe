---
id: fine-tune-thuc-te
title: Fine-tune thực tế: từ dữ liệu đến triển khai
part: 9
level: 2
minutes: 45
prereq: peft can-chinh
---
Đa số lần fine-tune thất bại vì dữ liệu và cách đo, không vì siêu tham số. Bài này đi theo thứ tự công việc thật.

## Có nên fine-tune không?

| Triệu chứng | Thuốc |
|---|---|
| Thiếu kiến thức mới hoặc riêng | **RAG**, không phải fine-tune |
| Không theo định dạng | prompt, đầu ra có cấu trúc |
| Giọng văn, quy ước ngầm khó tả bằng lời | **fine-tune** |
| Model lớn làm tốt nhưng đắt | **chưng cất** vào model nhỏ |
| Việc hẹp, lưu lượng rất lớn | **fine-tune** model nhỏ |
| Cần suy luận tốt hơn, có bộ chấm tự động | RL ([[rl-suy-luan]]) |

Fine-tune dạy **cách làm** tốt hơn dạy **sự thật**. Nhồi sự thật mới bằng SFT còn có thể làm model bịa nhiều hơn.

## Quy trình

1. Mốc: prompt tốt nhất + model mạnh, chấm trên tập kiểm tra **đã khóa**.
2. Dữ liệu: 200–1.000 mẫu **rất sạch** trước. Mỗi mẫu hãy tự hỏi: "tôi có muốn model trả lời y như vậy không?"
3. Bỏ trùng, chia tập **theo nguồn**, kiểm rò rỉ.
4. LoRA/QLoRA trên model base hoặc instruct phù hợp.
5. So với mốc trên cùng tập, cộng một bộ kiểm tra **năng lực chung** để thấy mất mát.
6. Gộp adapter hoặc phục vụ adapter riêng, triển khai dần ([[van-hanh]]).

## Chia sai là điểm ảo

Dữ liệu thật có nhiều bản gần giống nhau (mẫu đơn, câu hỏi lặp). Chia ngẫu nhiên thì bản sao nằm ở cả hai phía:

```python
import numpy as np
rng = np.random.default_rng(0); d = 40
centers = rng.normal(size=(150, d)); y_c = rng.integers(0, 2, 150)                       # 150 customers with 8 near-identical tickets each; labels are pure noise
src = np.repeat(np.arange(150), 8); X = centers[src] + .15 * rng.normal(size=(1200, d)); y = y_c[src]
def nn_acc(tr, te): D = ((X[te][:, None] - X[tr]) ** 2).sum(-1); return (y[tr][D.argmin(1)] == y[te]).mean()
p = rng.permutation(1200); q = rng.permutation(150); te = np.isin(src, q[:30])
print(f"random split    accuracy {nn_acc(p[240:], p[:240]):.2f}  <- looks brilliant"); print(f"split by source accuracy {nn_acc(np.where(~te)[0], np.where(te)[0]):.2f}  <- the truth: nothing was learnable")
```

::play leak::

## Mặt nạ loss và chat template

Chỉ tính loss trên phần **trợ lý** nói. Nếu tính cả phần người dùng, model học đóng vai người dùng. Hãy in ra một mẫu đã mã hóa và nhìn tận mắt: đây là lỗi hay gặp nhất.

```python
def render(msgs):
    ids, mask = [], []
    for role, txt in msgs:
        head = [f"<|{role}|>"]; body = txt.split() + ["<|end|>"]; ids += head + body; mask += [0] + [int(role == "assistant")] * len(body)     # the end token must be learned, or the model never stops
    return ids, mask
ids, m = render([("system", "Trả lời ngắn."), ("user", "Thủ đô của Pháp?"), ("assistant", "Paris.")])
print(" ".join(f"[{t}]" if k else t for t, k in zip(ids, m))); print("tokens in [ ] carry loss:", sum(m), "of", len(m))
lens = np.random.default_rng(1).lognormal(5.5, .8, 2000).clip(20, 2048).astype(int)
def padded(L, b=8): return sum(max(L[i:i + b]) * len(L[i:i + b]) for i in range(0, len(L), b))
print(f"useful tokens: random batches {lens.sum() / padded(lens):.0%}, batches sorted by length {lens.sum() / padded(np.sort(lens)):.0%}, packing close to 100%")
```

## Mã khởi đầu (TRL 1.x)

```py
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

data = load_dataset("json", data_files={"train": "train.jsonl", "eval": "eval.jsonl"})   # {"messages": [{"role": ..., "content": ...}]}
trainer = SFTTrainer(
    model="Qwen/Qwen3-8B",
    train_dataset=data["train"], eval_dataset=data["eval"],
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    args=SFTConfig(output_dir="out", num_train_epochs=2, learning_rate=1e-4,
                   per_device_train_batch_size=2, gradient_accumulation_steps=8, max_length=2048,
                   assistant_only_loss=True, bf16=True, eval_strategy="steps", eval_steps=50, logging_steps=10),
)
trainer.train(); trainer.save_model("adapter")
```

Theo tài liệu TRL: `assistant_only_loss=True` cần chat template có đánh dấu `{% generation %}`; các họ quen như Qwen3 được vá tự động. API đổi nhanh, hãy đối chiếu [trang SFTTrainer](https://huggingface.co/docs/trl/sft_trainer).

## Siêu tham số khởi điểm

| Núm | Bắt đầu | Dấu hiệu cần đổi |
|---|---|---|
| Tốc độ học (LoRA) | 1e-4 đến 2e-4 | loss nhảy: giảm; đứng yên: tăng |
| Hạng $r$ | 16 | dữ liệu nhiều, việc phức tạp: 32–64 |
| Số vòng | 1–3 | loss kiểm tra tăng: dừng |
| Lô hiệu dụng | 16 | nhiễu: tăng |

Nhìn đường loss **kiểm tra**, nhưng chọn bản cuối bằng **độ đo của việc thật**: loss thấp nhất không nhất thiết là bản tốt nhất.

## Triển khai

- **Gộp** adapter vào trọng số: nhanh nhất khi phục vụ. Gộp trên bản 16 bit, rồi mới lượng tử hóa.
- **Nhiều adapter, một model nền** (`--enable-lora` của vLLM): mỗi khách hàng một adapter.
- Dùng **đúng chat template** lúc huấn luyện. Lệch template là lý do số một khiến "huấn luyện tốt, chạy thật dở".

> **Bẫy pháp lý:** kiểm giấy phép dữ liệu, giấy phép model, và điều khoản dùng đầu ra của model khác để huấn luyện. Xóa dữ liệu cá nhân trước, vì sau khi huấn luyện thì gần như không gỡ được ([[hoc-lien-tuc]]).

```quiz
Q: Model thiếu kiến thức về sản phẩm mới. Fine-tune hay RAG?
A: RAG; fine-tune hợp với cách làm, giọng văn, định dạng hơn là sự thật thay đổi.
Q: Vì sao phải chia tập theo nguồn?
A: Các bản gần giống nhau nằm ở cả hai tập làm điểm cao ảo dù model chỉ học vẹt.
Q: Quên tính loss trên token kết thúc thì sao?
A: Model không học lúc nào dừng và viết mãi.
Q: Huấn luyện tốt nhưng chạy thật dở, kiểm gì đầu tiên?
A: Chat template lúc phục vụ có giống lúc huấn luyện không.
```
