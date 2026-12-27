---
title: Quantization: GPTQ, AWQ, GGUF, FP8, TurboQuant and model compression
---
Going from 16 bits to 4 makes a model 4 times smaller **and faster**, because generation speed is set by memory bandwidth.

## Basics: scale and zero point

$$q=\text{clip}\Big(\text{round}\big(\tfrac xs\big)+z\Big),\qquad \hat x=s(q-z)$$

Symmetric: $z=0$, $s=\max|x|/(2^{b-1}-1)$. Asymmetric uses both min and max.

**By hand, symmetric 4-bit** (levels −7..7): $x=(0.7,-0.33,0.02)$: $s=0.1$, $q=(7,-3,0)$, $\hat x=(0.7,-0.3,0)$. Add one outlier of 7.0 and $s=1$, so the three become $(1,0,0)$: **an outlier ruins everything**. Nearly every method below is a way to live with outliers.

::play quant::

::code 1::

## After training (PTQ)

| Name | Main idea |
|---|---|
| **LLM.int8()** | separate outlier channels and keep them at 16 bits |
| **SmoothQuant** | move outliers from activations into weights with scale factors |
| **GPTQ** | quantize column by column, **compensating** the rest using the Hessian |
| **AWQ** | protect the important channels (large activations) |
| GGUF k-quants, imatrix | llama.cpp's format, mixing bit widths |
| **QuaRot, SpinQuant** | **rotate** weights so outliers dissolve |
| AQLM, QuIP# | multi-dimensional codebooks; good at 2 bits |
| VPTQ | vector codebooks optimized with second-order information; aims at 2 bits |
| AutoRound (SignRound) | **learn** whether to round up or down with signed gradients, about 200 steps |
| HIGGS | Hadamard rotation, then an MSE-optimal grid; no calibration data |
| HQQ, bitsandbytes NF4 | fast, no calibration data |
| FP8, MXFP4, NVFP4 | hardware-standard low-bit floats; gpt-oss ships in MXFP4 |

**GPTQ in one sentence:** rounding a column causes an output error; adjust the columns not yet rounded to cancel it.

::code 2::

## Random rotation and TurboQuant

Multiply vectors by a random orthogonal matrix: outliers spread over all dimensions while inner products stay **unchanged**. After rotation each coordinate follows a known distribution, so a fixed set of levels works without calibration. **TurboQuant** (Google) does this for KV caches and vector search, adding 1 bit for the residual so inner-product estimates are unbiased. **RaBitQ** belongs to the same family, used in vector search ([[ann]]).

::code 3::

## During training (QAT)

Round in the forward pass and let the gradient pass straight through (**straight-through estimator**). Gemma 3 QAT, Kimi K2 Thinking (INT4). **BitNet b1.58**: weights are only −1, 0, 1.

::more Healing after compression::

When a model has first been **cut structurally** and only then quantized, who should be the teacher? QAT keeps training on labels; ordinary distillation uses the 16-bit version of the already-cut model as teacher, so it cannot exceed that version. [Quantization-Aware Healing](https://huggingface.co/blog/MultiverseComputingCAI/quantization-aware-healing) (2026) goes straight to the **original model before the cut**: an output distribution does not depend on architecture, so a 120B teacher can teach a 60B student running in 4 bits. According to the authors, the 4-bit version beats its own 16-bit version on 7 of 9 benchmarks. Remember that it wins because it had **an extra round of learning**, not because 4 bits are better than 16.

::end::

## Other compression

- **Pruning**: by magnitude, **SparseGPT**, **Wanda**; structured (drop heads, layers, experts: Minitron, REAP).
- **Lottery tickets** (2018): a large randomly initialized network contains a sparse subnetwork that, trained alone from **its own** initial weights, reaches comparable accuracy. It partly explains why over-parameterized networks learn easily and prune well; but finding the ticket still requires training the large network first.
- **Distillation** ([[chung-cat]]), low-rank factorization.

## How to choose

8 bits loses almost nothing. Grouped 4-bit is the sweet spot. Below 4 bits, test carefully, especially maths, code and multilingual use: **measure on your own task**, because perplexity hides failures. For equal memory, a larger model at 4 bits usually beats a smaller one at 16.

```quiz
Q: Why is quantizing in small groups better than per matrix?
A: An outlier only spoils the scale of the group it belongs to.
Q: How does GPTQ differ from plain rounding?
A: After rounding one column it adjusts the remaining ones, using the Hessian of the inputs, to compensate the output error.
Q: Why is an orthogonal rotation useful and safe?
A: It spreads outliers evenly but preserves inner products, so in theory the result does not change.
Q: Why does 4-bit usually generate faster even though it must be unpacked?
A: Decoding is limited by reading weights from memory; fewer bytes are read faster.
```
