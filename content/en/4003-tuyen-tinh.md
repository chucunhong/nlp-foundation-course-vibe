---
title: Linear attention, SSMs, Mamba, DeltaNet and KDA
---
Can we read long sequences with **fixed memory** like an RNN yet train in parallel like a Transformer? The answers given since 2020 lead to the hybrid models of 2026.

## Drop softmax, change the order of multiplication

Softmax forces you to compute $QK^\top$ ($n\times n$) first. Replace it with a feature map $\phi$ and the product becomes associative:

$$\underbrace{(\phi(Q)\phi(K)^\top)}_{n\times n}V=\phi(Q)\underbrace{(\phi(K)^\top V)}_{d\times d}$$

::math::
**Meaning.** Both sides are the same product of three matrices; the only difference is **which pair is multiplied first**. $\phi$ is a function that makes numbers positive, standing in for softmax. Under each brace is the size of the table that must be built.

**Why.** Matrix multiplication lets you move the brackets: $(AB)C=A(BC)$. Softmax does not, because it needs the whole row of $n$ scores before dividing. Dropping softmax is the price for putting the brackets on the right.

**Example.** $n=10{,}000$ tokens, $d=100$. Left brackets: about $2n^2d=2\cdot10^{10}$ multiplications. Right brackets: $2nd^2=2\cdot10^8$. The same result, 100 times cheaper.
::endmath::

Written over time, that is an RNN with a **matrix state**:

$$S_t=S_{t-1}+k_tv_t^\top,\qquad o_t=S_t^\top q_t$$

::math::
**Meaning.** $S$ is a notebook of fixed size. $k_tv_t^\top$ writes "key $k_t$ goes with value $v_t$". $S_t^\top q_t$ opens the notebook with the question $q_t$.

**Why.** Expanded: $S^\top q=\sum_i v_i\,(k_i\cdot q)$. Values whose keys resemble the question are taken in larger amounts. So this is still attention, only without the softmax step.

**Example.** Write key $(1,0)$ with value 5, then key $(0.6,0.8)$ with value 10. Ask $(1,0)$: you get $5\cdot1+10\cdot0.6=11$ when you wanted 5. Two similar keys have blended: this is the weakness later versions repair.
::endmath::

$S$ acts like a soft hash table: write a pair $(k,v)$ with an outer product, read with a query. Its size stays fixed no matter how many tokens go by.

**By hand:** write $k_1=(1,0)\to v_1=(5,0)$, then $k_2=(0,1)\to v_2=(0,7)$. $S=\begin{pmatrix}5&0\\0&7\end{pmatrix}$. Reading $q=(1,0)$ gives $(5,0)$. Now rewrite $k=(1,0)\to(9,0)$: the read gives $(14,0)$, **wrong**. Pure accumulation cannot overwrite. The whole line of descent below is about fixing this.

::play delta::

## How the update rule evolved

| Model | $S_t=$ | What it adds |
|---|---|---|
| Linear attention (2020) | $S_{t-1}+k_tv_t^\top$ | the origin |
| RetNet (2023) | $\gamma S_{t-1}+k_tv_t^\top$ | uniform, constant forgetting |
| Mamba-2, GLA | $\alpha_tS_{t-1}+k_tv_t^\top$ | input-dependent forgetting |
| DeltaNet | $(I-\beta_tk_tk_t^\top)S_{t-1}+\beta_tk_tv_t^\top$ | **erase the right address**, then write |
| Gated DeltaNet | $\alpha_t(I-\beta_tk_tk_t^\top)S_{t-1}+\beta_tk_tv_t^\top$ | both |
| **KDA** (Kimi, 2025) | $(I-\beta_tk_tk_t^\top)D_tS_{t-1}+\beta_tk_tv_t^\top$ | each channel forgets at its own rate |
| Gated DeltaNet-2 (2026) | $(I-k_t(b_t\odot k_t)^\top)D_tS_{t-1}+k_t(w_t\odot v_t)^\top$ | separate erase and write gates |
| **Gated DeltaProduct** (Dory2.0, Mistral 5; December 2026) | apply the delta rule **several times in a row** per token (Dory2.0: 3), then read once | a product of reflections: can represent rotations and permutations |

::math::
**Meaning.** $S$ is a lookup book: the key $k_t$ is an address and $v_t$ the content to write. $k_tk_t^\top S$ is "whatever sits at address $k_t$". $\beta_t$ is how much to erase and write, $\alpha_t$ or $D_t$ how much the whole book fades.

**Why.** With addition alone, a reused address holds old and new together. $I-\beta_tk_tk_t^\top$ removes the content of exactly that address and leaves the others, so overwriting is clean. Erasing is complete when $\|k_t\|=1$ and $\beta_t=1$.

**Example.** Address 1 holds 5 and we write 9. Addition alone reads 14, wrong. The delta rule with $\beta=1$: $5-5+9=9$, right. With $\beta=0.5$: $5-2.5+4.5=7$, half a change of mind.
::endmath::

The delta rule has a lovely reading: $\beta_tk_t(v_t-S_{t-1}^\top k_t)^\top$ is **one step of gradient descent** on the error $\frac12\|S^\top k_t-v_t\|^2$. The model is learning while it reads. **Titans and TTT** go further: the state is a whole small network trained at run time.

::code 1::

Once pairs outnumber dimensions, memory blurs. That is the **capacity limit**, and the reason hybrids keep a few true attention layers.

::more Why repeat the delta step?::

**Why repeat the delta step?** With $\beta=2$ and a unit vector $k$, $I-2kk^\top$ is a **reflection** (determinant $-1$). One step can only reflect once, so it cannot rotate three items $a\to b\to c\to a$ (a cyclic permutation has determinant $+1$ and is not the identity). Two reflections in a row can. This lets the model **track state** better, for example who is holding the ball.

::code 2::

::end::

::more Fixing the read instead of the write (CCQ, EMNLP 2026 best paper)::

GLA, DeltaNet and Gated DeltaNet all fix how the state is **written**. The **Curvature-Conditioned Query** ([Le 2026](https://arxiv.org/abs/2606.01294)) fixes how it is **read**. Softmax has a denominator, so keys compete for a total of 1. Linear attention drops the denominator, so similar keys pile up into background noise and drown the item you want.

Taylor-expand the log of that denominator around $q=0$ and the second-order term is exactly the **covariance of the keys written so far**, $\Sigma_t$. It can be accumulated just like the state. Before reading, shrink the query along the directions where the keys spread the most:

$$q^{\text{clean}}=(I-\lambda_t\Sigma_t)\,q,\qquad o=S_t^\top q^{\text{clean}}$$

::math::
**Meaning.** $\Sigma_t$ tells in which directions the stored keys crowd. $I$ means "keep as is". $(I-\lambda\Sigma)q$ is the question after **removing the part that lies in the crowded direction**.

**Why.** Where too many keys overlap, reading returns mostly noise. Asking more softly there lets the signal in quiet directions stand out.

**Example.** Direction 1 is crowded (0.9), direction 2 quiet (0.1), $\lambda=0.8$. The question $(1,1)$ becomes $(1-0.72,\ 1-0.08)=(0.28,\ 0.92)$: from balanced to leaning clearly towards the less noisy side.
::endmath::

The model learns $\lambda_t\in(0,1)$. The price is one extra $d\times d$ matrix and one vector per head.

::code 3::

This is the most favourable case: the crowd lies along one direction and the needle lies off it. If the needle sits in the crowded direction too, the method does not help.

::end::

## Other ways around the $n\times n$ matrix

- **Linformer** (2020): project $K,V$ from $n$ rows down to a fixed $k$, because the attention matrix is close to low rank. Limits: fixed length, hard to make causal.
- **Performer** (2020): exact softmax **in expectation** through positive random features (FAVOR+). With $w\sim\mathcal N(0,I)$: $e^{q\cdot k}=\mathbb E_w\big[e^{w\cdot q-\|q\|^2/2}\,e^{w\cdot k-\|k\|^2/2}\big]$.
- **Nyströmformer**: approximate with a few landmark points. **Reformer**: LSH hashing, so only nearby pairs are compared.
- **Hyena** (2023): drops attention altogether and alternates **long convolutions** (computed by FFT, $O(n\log n)$) with elementwise gates.

::math::
**Meaning.** On the left is the true attention score. On the right: draw many random directions $w$, each giving one number from $q$ alone and one from $k$ alone, multiply them and average ($\mathbb E_w$).

**Why.** $q$ and $k$ are now **separated**, so the part of every $k$ can be summed once and reused for every $q$: cost grows like $n$ instead of $n^2$. Subtracting $\|q\|^2/2$ makes up for the fact that the average of $e^{w\cdot a}$ is $e^{\|a\|^2/2}$.

**Example.** One dimension, $q=k=1$, true answer $e=2.72$. Drawing $w=0$ gives $0.37$; $w=1$ gives $2.72$; $w=2$ gives $20.1$. The average over very many draws is 2.72, but single draws swing widely, so many directions are needed.
::endmath::

::code 4::

The longer the vectors (the sharper the attention), the larger the error: the approximation is worst exactly where one token must be read precisely. That is why this group did not replace attention in LLMs, while hardware-aware exact methods such as FlashAttention won.

## SSMs and Mamba

The second branch starts from continuous dynamical systems: $h'(t)=Ah(t)+Bx(t)$. Discretized: $h_t=\bar Ah_{t-1}+\bar Bx_t$.

- **S4** (2021): a special $A$ (HiPPO) for long memory; fixed coefficients, so it runs as a convolution.
- **Mamba** (2023): make $\bar A,\bar B$ **depend on the input** (selectivity). No longer a convolution, so it uses a parallel scan.
- **Mamba-2** (2024): shows selective SSMs are linear attention with forgetting (**state-space duality**), much faster on GPUs.
- **Mamba-3** (ICLR 2026): better discretization, complex-valued state, multi-input multi-output.
- **RWKV, Griffin/Hawk (RG-LRU), xLSTM, HGRN, LFM**: other siblings.

::more Why does Mamba-3 need complex numbers?::

([Lahoti 2026](https://arxiv.org/abs/2603.15569)) Mamba-2 multiplies its state by a real number between 0 and 1, so all it can do is **fade**. Some jobs need **rotation**, such as tracking parity: flip on a 1, hold on a 0. A complex number $e^{i\theta}$ rotates without shrinking the state.

::code 5::

The other two changes target generation speed. When generating one token at a time, a GPU mostly waits for memory, so each time Mamba-3 reads the state it passes several vectors in and out at once (**MIMO**): up to 4 times more arithmetic in nearly the same time. At 1.5B parameters the authors report about 1.9 points over Mamba-2.

::end::

**Why can this RNN run in parallel?** The step $h_t=a_th_{t-1}+b_t$ is associative: two steps $(a_1,b_1),(a_2,b_2)$ merge into $(a_2a_1,\ a_2b_1+b_2)$. Associativity lets you evaluate as a tree with $O(\log n)$ depth.

::code 6::

## Hybrids: the provisional verdict of 2026

Mix about 3 linear layers with 1 attention layer: linear layers handle compression and general context, attention layers handle **exact lookup**.

| Model | Ratio |
|---|---|
| Jamba (2024) | 7 Mamba : 1 attention |
| Qwen3-Next, Qwen3.5 → Qwen4 | 3 Gated DeltaNet : 1 gated attention or QSA |
| Kimi Linear, Kimi K3 | 3 KDA : 1 MLA |
| Nemotron 3 | mostly Mamba-2, a few GQA layers |
| Ling 3.x | 7 KDA : 1 MLA or CSA |
| Mistral 5 Flash; Nano | 40 Gated DeltaProduct + 12 sparse MQA; 32 + 8 |

The other camp (DeepSeek, GLM, MiniMax M3) chose sparse attention over linear. MiniMax used Lightning Attention in M1 and dropped it in M2.

::more At what level to mix: layer, head, branch or token?::

**At what level do you mix?** The survey [2609.39661](https://arxiv.org/abs/2609.39661) names four levels, from coarse to fine:

| Level | How it mixes | Examples |
|---|---|---|
| Layer | one mechanism per layer, on a fixed schedule or by choosing which layers keep attention | Jamba, Samba, the models in the table above; Jet-Nemotron (search), LightTransfer (converts "lazy" layers) |
| Head | within a layer some heads see everything, the rest use a state or a window | Hymba, Falcon-H1; DuoAttention, HydraHead (find the **retrieval heads** and keep only those) |
| Branch | two memories run in parallel and are merged by a gate | Infini-attention, Titans ([[tri-nho-dai]]), DART |
| Token | recent tokens keep their KV; old ones go into a state, except important ones | LoLCATs, LoLA, STILL |

Of the 58 published architectures the survey could classify, hybrids make up 0/6 in 2022–2023, 9/25 in 2024–2025 and 17/27 in 2026 (up to 22 September). Yet all 11 of the strongest open models it examined **still have a path that looks up tokens directly**: compressed state complements attention but has not replaced it.

::end::

```quiz
Q: Why does dropping softmax reduce the cost from $O(n^2)$ to $O(n)$?
A: Matrix multiplication is associative: compute the $d\times d$ product $\phi(K)^\top V$ first and never form an $n\times n$ matrix.
Q: Which flaw of linear attention does the delta rule fix?
A: Accumulation cannot overwrite. Delta reads the old value at that key, subtracts it, then writes the new one.
Q: How does KDA differ from Gated DeltaNet?
A: The forgetting factor is a per-channel vector (diagonal $D_t$) instead of one number per head.
Q: Why do hybrids still need some full attention layers?
A: A fixed-size state has finite capacity, so exact lookup blurs; attention can reach every original token.
Q: What condition lets a recurrence be computed in parallel?
A: The merge operation must be associative, so it can be evaluated as a tree of depth $O(\log n)$.
```
