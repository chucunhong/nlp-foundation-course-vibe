---
title: Practical fine-tuning: from data to deployment
---
Most fine-tuning projects fail because of data and measurement, not hyperparameters. This lesson follows the order of the real work.

## Should you fine-tune at all?

| Symptom | Remedy |
|---|---|
| Missing new or private knowledge | **RAG**, not fine-tuning |
| Does not follow the format | prompting, structured output |
| Tone or tacit conventions that are hard to describe | **fine-tune** |
| A large model does it well but costs too much | **distil** into a small one |
| A narrow task with huge traffic | **fine-tune** a small model |
| Needs better reasoning and has an automatic grader | RL ([[rl-suy-luan]]) |

Fine-tuning teaches **ways of doing** better than **facts**. Stuffing in new facts with SFT can even make a model hallucinate more.

## The process

1. Baseline: the best prompt + a strong model, scored on a **frozen** test set.
2. Data: start with 200–1,000 **very clean** examples. For each, ask "do I want the model to answer exactly like this?"
3. Deduplicate, split **by source**, check for leaks.
4. LoRA/QLoRA on a suitable base or instruct model.
5. Compare with the baseline on the same set, plus a check of **general ability** to see what was lost.
6. Merge the adapter or serve it separately, and roll out gradually ([[van-hanh]]).

## A wrong split gives a fake score

Real data contains many near-duplicates (forms, repeated questions). With a random split the copies land on both sides:

::code 1::

::play leak::

## Loss masks and chat templates

Compute loss only on what the **assistant** says. If user text is included, the model learns to play the user. Print one tokenized example and look at it with your own eyes: this is the most common bug.

::code 2::

## Starter code (TRL 1.x)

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

From the TRL docs: `assistant_only_loss=True` needs a chat template with `{% generation %}` markers; known families such as Qwen3 are patched automatically. The API moves fast, so check the [SFTTrainer page](https://huggingface.co/docs/trl/sft_trainer).

## Starting hyperparameters

| Dial | Start | Signs to change it |
|---|---|---|
| Learning rate (LoRA) | 1e-4 to 2e-4 | loss jumps: lower; flat: raise |
| Rank $r$ | 16 | lots of data, complex task: 32–64 |
| Epochs | 1–3 | validation loss rises: stop |
| Effective batch | 16 | noisy: raise |

Watch the **validation** loss, but choose the final checkpoint by the **metric of the real task**: the lowest loss is not necessarily the best version.

## Deployment

- **Merge** the adapter into the weights: fastest to serve. Merge into the 16-bit version, then quantize.
- **Many adapters on one base** (vLLM's `--enable-lora`): one adapter per customer.
- Use the **same chat template** as in training. A template mismatch is the number one reason for "trained well, performs badly".

> **Pitfall, legal:** check the data licence, the model licence, and the terms on training with another model's outputs. Remove personal data first, because it is nearly impossible to remove after training ([[hoc-lien-tuc]]).

```quiz
Q: The model lacks knowledge of a new product. Fine-tune or RAG?
A: RAG; fine-tuning suits ways of working, tone and format better than changing facts.
Q: Why split by source?
A: Near-duplicates in both sets inflate the score even though the model only memorized.
Q: What happens if the end token carries no loss?
A: The model never learns when to stop and keeps writing.
Q: Training looked good but production is bad. What do you check first?
A: Whether the chat template at serving time matches the one used in training.
```
