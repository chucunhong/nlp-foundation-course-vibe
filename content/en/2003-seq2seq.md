---
title: Seq2seq and the birth of attention
---
This is the hinge of the whole course: attention was invented to patch one specific flaw in seq2seq, and three years later it swallowed everything else.

## Encoder–decoder and its bottleneck

An encoder RNN reads the source sentence and hands its last state to a decoder RNN that generates the target (Sutskever 2014). Everything in a 40-word sentence must squeeze through **one** vector. Quality dropped visibly on long sentences; the trick of the day was to reverse the source so that the first words were closer together.

## Bahdanau attention (2014)

Keep **all** encoder states $h_1..h_n$. At each generation step the decoder asks "where should I look now?":

1. Score: $e_{ti}=v^\top\tanh(W_ss_{t-1}+W_hh_i)$
2. Normalize: $\alpha_{ti}=\text{softmax}_i(e_{ti})$
3. Mix: $\text{context}_t=\sum_i\alpha_{ti}h_i$

::math::
**Meaning.** $s_{t-1}$ says how far the writing has got and $h_i$ holds the content of source word $i$. $e_{ti}$ is how well they match, $\alpha_{ti}$ the share of attention for word $i$, and $\text{context}_t$ a summary of the source **for this step only**.

**Why.** The two vectors come from different networks, so $W_s$ and $W_h$ bring them into one space before comparing. $\tanh$ keeps numbers between $-1$ and 1, and $v$ gathers them into a single score.

**Example.** With single numbers, all weights 1 and $s=0.5$. A word with $h=1$: $\tanh(1.5)=0.91$. A word with $h=-1$: $\tanh(-0.5)=-0.46$. Softmax: 80% and 20%.
::endmath::

Score, softmax, mix: self-attention keeps the same three steps and only changes how the ingredients are made.

**By hand:** scores $(2,1,0)$ give $\alpha=(0.665,0.245,0.090)$. With $h=(1,0),(0,1),(1,1)$: context $=(0.755,0.335)$.

::play attention::

::code 1::

Additive attention has random parameters here, so it looks in the wrong place until trained. Dot-product attention looks at the right place immediately because "similarity" is what it measures by construction.

## Attention variants before 2017

| Name | Main idea |
|---|---|
| Global / local (Luong 2015) | look everywhere, or in a window around a predicted position |
| Hard attention | pick exactly one place; not differentiable, trained with REINFORCE |
| Coverage | remember where you have looked, to avoid repeating or skipping |
| **Pointer network**, copy, pointer-generator | use attention weights as a distribution to **copy** source words; good for summarization and names |
| Self-attention inside LSTMs | a sentence looks at itself, forerunner of the Transformer |

## Two other branches of sequence modelling

**CTC** (2006): for when you do not know which input frame produced which output (speech, OCR). Add a blank symbol `_`, allow repeats, and sum the probability of every alignment that collapses to the same answer. `cc_aa_t` and `_c_aat` both collapse to `cat`.

::code 2::

**RNN-T** (transducer) adds a language model to CTC and suits live speech recognition. **ConvS2S, ByteNet, WaveNet** use dilated causal convolutions to run in parallel; they are the bridge to the Transformer.

## Training differs from use

**Teacher forcing**: during training the decoder always receives the **correct** previous token, so all steps can run in parallel (with a Transformer) and learning is stable. At generation time it reads **its own** tokens. One mistake puts it in a state never seen in training, and errors build up: this is **exposure bias**.

- **Scheduled sampling** (2015): during training, gradually replace correct tokens by the model's own samples, with rising probability. Simple, but the gradient is biased and parallelism is lost.
- **Sequence-level training** (MIXER, minimum risk): optimize BLEU directly with REINFORCE. An ancestor of RLHF ([[can-chinh]]).
- **Professor forcing**: a discriminator makes the hidden states of the two modes look alike.
- **Today**: pretraining still uses pure teacher forcing. Huge data makes mistakes rarer, and RL and on-policy distillation ([[chung-cat]]) train the model on its own outputs.

## From here to the Transformer

Bahdanau removed the bottleneck but still needed a sequential RNN. The question in 2017 was: if attention already lets every position see every other, **what is the RNN still for?** The answer is in [[self-attention]].

```quiz
Q: Which flaw of seq2seq did Bahdanau attention patch?
A: The bottleneck: the whole source sentence was compressed into one fixed vector. Attention gives the decoder access to all encoder states.
Q: Name the three steps shared by every soft attention mechanism.
A: Score relevance, softmax into weights, take the weighted sum of the values.
Q: What does a pointer network do with attention weights?
A: It uses them directly as the output distribution over input positions, so it can copy source words.
Q: What is the blank symbol in CTC for?
A: It lets a frame emit nothing, and separates two identical adjacent characters (as in "ll").
```
