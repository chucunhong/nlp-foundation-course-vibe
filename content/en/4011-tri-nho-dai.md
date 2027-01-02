---
title: Long memory: from Neural Turing Machines to Infini-attention and prompt compression
---
A context window is always finite. Since 2014 the field has asked one question over and over: **where do we keep the past, and how do we read it back?** Every method is a point on three axes: raw or compressed, clearly addressed or blended, fixed or growing in size.

## Learnable external memory (2014–2016)

**Memory Networks** store each sentence as a vector, read by attention, and repeat for several "hops" to reason in steps. The **Neural Turing Machine** can also **write**. In a memory matrix $M$ each row is a slot, addressed by content:

$$w_i=\text{softmax}_i\big(\beta\cos(k,M_i)\big),\qquad r=\sum_iw_iM_i$$

::math::
**Meaning.** $k$ is what we look for and $M_i$ the content of memory cell $i$. Compare them by $\cos$, turn that into shares $w_i$, and read out a mixture $r$ of the cells.

**Why.** We look up by **content**, not by cell number, like recalling a song from one line. Softmax gives the lookup a derivative so it can be learned; $\beta$ makes it sharp or blurry.

**Example.** Two cells with similarity 0.9 and 0.1. $\beta=1$: 69% of the first and 31% of the second, rather blurred. $\beta=10$: 99.97% of the first, nearly an exact lookup.
::endmath::

$$M_i\leftarrow M_i\odot(1-w_i\,e)+w_i\,a$$

::math::
**Meaning.** Two steps on every cell $i$: **erase** (multiply by $1-w_ie$), then **write** (add $w_ia$). $w_i$ says how strongly this cell is pointed at.

**Why.** Adding alone would pile the new on top of the old. Erasing first makes real corrections possible. The vector $e$ erases chosen dimensions and leaves the others.

**Example.** Old cell $(4,2)$, half pointed at $w=0.5$, erase all $e=(1,1)$, write $a=(10,0)$: $(4\cdot0.5+5,\ 2\cdot0.5+0)=(7,1)$. A cell that is not pointed at, $w=0$, stays $(4,2)$.
::endmath::

$\beta$ is the sharpness, $e$ the erase vector, $a$ the add vector. The original also shifts the address to neighbouring slots, to copy sequences in order.

**By hand:** old slot $(4,2)$, $w=1$, $e=(1,0)$, $a=(9,0)$: new slot $(9,2)$. Only the first dimension is overwritten. With $w=0.5$: $(4\cdot0.5+4.5,\ 2)=(6.5,2)$: a blurred address gives a blurred write.

::code 1::

A soft address is differentiable but smears neighbouring slots; a sharp one is clean but passes little gradient. This "erase, then write" rule returns later in DeltaNet and KDA ([[tuyen-tinh]]). These networks were hard to train and lost to the Transformer, but a **memory table addressed by content** is exactly attention.

## Carrying the past into the next segment (2019–2024)

| Method | Keeps | How far it sees |
|---|---|---|
| **Transformer-XL** | hidden states of the previous $m$ tokens, no gradient into them | $L\cdot m$ |
| **Compressive Transformer** | the same, with older parts compressed $c$ times | $L(m+c\,m_c)$ |
| **RMT** (Recurrent Memory) | a few memory tokens at the start and end of each segment | unlimited, but fading |
| **Landmark** | every old block, with one landmark token per block for selection | the whole sequence |
| **InfLLM** | old blocks in RAM, fetched when needed; no retraining | the whole sequence |
| **Infini-attention** | a window plus a linear memory matrix, mixed by a gate | unlimited, fixed capacity |

**By hand:** 12 layers, $m=512$: Transformer-XL sees $12\cdot512=6{,}144$ tokens back. Add $m_c=512$ compressed entries with $c=3$: $12(512+1536)=24{,}576$.

::play reach::

**Infini-attention** keeps a matrix $M$ and a vector $z$ per head, with $\sigma=\text{ELU}+1$:

$$M\leftarrow M+\sigma(K)^\top V,\quad z\leftarrow z+\sum_t\sigma(K_t),\qquad A_{\text{mem}}=\frac{\sigma(Q)M}{\sigma(Q)z},\qquad A=g\,A_{\text{mem}}+(1-g)A_{\text{window}}$$

::math::
**Meaning.** $M$ accumulates key–value pairs, $z$ accumulates the keys alone. Reading divides $M$ by $z$. $g$ is a gate choosing between the distant memory and the nearby window.

**Why.** Values that keep adding up would swell; dividing by the total of the keys turns them back into a **weighted average**, the very job of softmax's denominator.

**Example.** With single numbers: write key 1 with value 4, key 3 with value 8. $M=1\cdot4+3\cdot8=28$, $z=4$. Reading: $28/4=7$. The window returns 3 and $g=0.25$: the result is $0.25\cdot7+0.75\cdot3=4$.
::endmath::

> **Pitfall:** read fixed-memory results with suspicion. A Hugging Face team tried to reproduce Infini-attention and called it [a failed experiment](https://huggingface.co/blog/infini-attention). A "find the passkey a million tokens back" demo needs to remember **one** thing; real contexts hold thousands.

## Measure it: which memory remembers what?

Insert 600 key–value pairs, then ask for each. Compare three ways: a window, a fixed matrix, and a block store with landmarks.

::code 2::

- **Window**: perfect, then drops straight to guessing.
- **Fixed state**: remembers the recent well and blurs the old. About $d$ pairs reach its capacity; no trick beats the limit on information.
- **Block store**: distance does not matter, but memory grows with the sequence, and with one landmark for 20 pairs the **wrong blocks are picked** about a third of the time. This is the same failure as retrieval in RAG.

That is why the 2026 hybrids combine a fixed state with a few real attention layers.

## Prompt compression: drop text before reading

Instead of changing the model, shorten the input.

| Type | Examples | How |
|---|---|---|
| Drop tokens | **LLMLingua**, Selective Context | a small model measures surprise; predictable tokens go |
| Learned dropping | LLMLingua-2 | classify each token as keep or drop |
| Write a summary | RECOMP, agent history compaction | generate or extract the sentences the question needs |
| Compress into vectors | **Gist tokens**, AutoCompressor | learn a few virtual tokens that replace a passage |

::code 3::

Predictable words ("of the item is") go first; numbers and rare words stay, and the text is still readable. But look at the last lines: under heavy compression "of the delivery" disappears, so 14 days counted from when? Negations ("not", "unless") are often statistically predictable yet flip the meaning, so always measure with real questions.

**When should you compress?** When the part that changes on every call is long and padded. For a fixed part, a **prompt cache** is cheaper and loses nothing ([[kv-cache]]); compression that varies per call also breaks the cache.

## How to choose

| Need | Choose |
|---|---|
| Look up one exact thing far away | sparse attention, RAG |
| Follow the thread of a very long sequence | fixed state, hybrid models |
| Remember across sessions | external memory as text ([[harness]]) |
| Cut cost today | cache first, compress second |

```quiz
Q: Which two operations does an NTM use to write to memory?
A: Erase with a vector e, then add a vector a, both scaled by the address weight w of each slot.
Q: Why can a fixed-size memory matrix not remember everything?
A: A d×d matrix holds about d pairs; beyond that, pairs overlap and the old ones blur.
Q: Why does "find one passkey in 1 million tokens" not prove good long memory?
A: It only needs one salient fact; real work needs many facts and the relations between them.
Q: When is a prompt cache better than prompt compression?
A: When the long part is the same across calls: caching is cheap and lossless, while compression that varies per call breaks the cache.
```
