---
title: Distributed training: DP, ZeRO, TP, PP
---
How much memory does it take to train a 70-billion-parameter model? The weights are only a small part.

**By hand:** with mixed-precision AdamW, each parameter needs: bf16 weight 2 bytes + gradient 2 + fp32 master copy 4 + $m$ 4 + $v$ 4 = **16 bytes**. 70 billion × 16 = 1,120 GB, before activations. An 80 GB GPU cannot hold that, so we must split.

## Four ways to split

| Method | What is split | What is communicated | When |
|---|---|---|---|
| **Data parallel** (DDP) | the batch | gradients (all-reduce) | the model fits on one GPU |
| **ZeRO / FSDP** | optimizer state, gradients, weights | gather weights when needed | the model is somewhat too large |
| **Tensor parallel** | each matrix | activations, inside each layer | within one NVLink machine |
| **Pipeline parallel** | layers into stages | activations between stages | across machines |

Add **sequence parallelism** (Ring Attention, Ulysses) along length, and **expert parallelism** for MoE. Large models combine them ("3D parallelism").

::play memory::

## Tensor parallelism is matrix algebra

The product $XW$ can be split by **columns** of $W$ (each GPU yields part of the output, then concatenate) or by **rows** (each GPU takes part of the input, then add). An FFN splits its first matrix by columns and its second by rows: nothing is sent between the two products, just one all-reduce at the end.

::code 1::

The ring sends about $2\times$ the gradient size per GPU, **regardless of the number of GPUs**. That is why it is used everywhere.

## ZeRO, stage by stage

- **ZeRO-1**: split $m,v$ and the fp32 copy.
- **ZeRO-2**: also split gradients.
- **ZeRO-3 / FSDP**: also split weights; gather them layer by layer for computation.

::code 2::

## Saving activation memory

- **Gradient checkpointing**: store activations only at some points and recompute during backward. About 30% extra computation.
- **Gradient accumulation**: sum gradients over several small batches before updating.
- **FlashAttention**, **offloading** to RAM.

## fp16, bf16 and loss scaling

Both have 16 bits but split them differently: **fp16** has 5 exponent and 10 fraction bits (more precise, narrow range: about $6\cdot10^{-8}$ to $65504$); **bf16** has 8 exponent and 7 fraction bits (coarser, same range as fp32). Gradients below $6\cdot10^{-8}$ become **0** in fp16. **Loss scaling**: multiply the loss by $S$ (for example $2^{16}$) before the backward pass and divide again before the update. The dynamic version skips the step and halves $S$ when gradients overflow, and doubles $S$ after a long stable stretch. bf16 almost never needs this, which is why it replaced fp16 for training.

::code 3::

## Hardware and failures

NVLink inside a machine is roughly ten times faster than the network between machines, so TP stays inside while PP and DP go across. A 10,000-GPU cluster has a hardware failure almost daily: checkpoint often and restart automatically. **DiLoCo** lets distant clusters synchronize only every few hundred steps.

**Tools:** PyTorch FSDP2, DeepSpeed, Megatron-LM, TorchTitan, Nanotron, JAX/MaxText.

```quiz
Q: About how many bytes per parameter does mixed-precision AdamW training need, and for what?
A: 16: weight 2, gradient 2, fp32 copy 4, $m$ 4, $v$ 4. Activations are extra.
Q: Why does the FFN split its first matrix by columns and its second by rows?
A: Each GPU's output from the first part is exactly the input its second part needs, so only one communication happens at the end.
Q: How does ZeRO-3 differ from ZeRO-2?
A: ZeRO-3 also splits the weights and gathers them layer by layer; with ZeRO-2 every GPU still holds all weights.
Q: What does gradient checkpointing trade?
A: It recomputes part of the forward pass so that not every activation must be stored.
```
