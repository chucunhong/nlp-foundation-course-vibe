---
title: Multimodality: ViT, CLIP, VLMs, speech and omni models
---
A Transformer does not care whether a token is a word or an image patch. The only problems are **turning everything into tokens** and **placing it in one shared space**.

## Images into tokens: ViT

Cut a 224×224 image into 16×16 patches: $14\times14=196$ "words", each $16\cdot16\cdot3=768$ numbers. Project linearly, add positions, feed an encoder.

::code 1::

## CLIP: learning from image–caption pairs

Two encoders, one for images and one for text. In a batch of $N$ pairs, pull matching pairs together and push the $N^2-N$ wrong ones apart (symmetric **InfoNCE**). Zero-shot classification: compare an image with "a photo of a {label}".

**SigLIP** replaces the softmax with a per-pair sigmoid, so it need not see the whole batch and scales easily.

::play contrastive::

::code 2::

## Language models that see (VLMs)

| Connection | Example | Main idea |
|---|---|---|
| Projection layer | **LLaVA** (2023) | ViT → MLP → place image tokens before the text. Simple, and it won |
| Cross-attention | Flamingo, Llama 3.2 Vision | insert layers that look at the image |
| Query resampler | BLIP-2 (Q-Former) | compress an image into a fixed number of tokens |
| Early fusion | Chameleon, Llama 4, Gemini | image and text in one model from the start |
| Encoder-free | Fuyu, EVE | patches go straight into the LLM |

**Supporting techniques:** dynamic resolution (Qwen2-VL), tiling, 2×2 token merging, **M-RoPE** for time–height–width, **DeepStack** (feed ViT features from several depths into several LLM layers).

::more Pointing at the right place in an image::

A robot grasping a mug, an agent clicking a button, a model counting objects: all of them must **point at a spot**. A model can express a location in three ways:

| Way | What the model writes | Weakness |
|---|---|---|
| Coordinates as text | `x="41.5" y="63.2"` | must memorize a coordinate system; many tokens; brittle at high resolution |
| Bin tokens | a separate token per coordinate bin | still has to memorize the coordinate system |
| **Select the image token itself** (MolmoPoint, 2026) | 3 tokens: patch → subpatch → location | needs a change of architecture |

[MolmoPoint](https://allenai.org/blog/molmopoint) uses attention itself: the `<PATCH>` token is the query, image patches are the keys, and the highest-scoring patch is chosen; then it zooms in and repeats. Each point costs 3 tokens instead of 8. An extra "no more points" choice lets the model stop when counting.

::code 3::

[Molmo 3](https://allenai.org/blog/molmo3) (12/2026) uses the same idea to outline whole objects (a **mask token**), and adds a probability that the object is present at all, so the model can say it found nothing.

::end::

## Reading documents

Invoices, forms, papers: meaning also lies in **where** the words are. Three generations:

1. **OCR + layout**: LayoutLM (2019) adds each word box's coordinates to its embedding, as a two-dimensional positional encoding.
2. **No OCR**: Donut (2021) and Pix2Struct read the image directly and generate JSON or Markdown.
3. **Large VLMs**: a high-resolution page image in, structured text out. Most convenient, but they can **invent plausible numbers**, an error older OCR rarely made.

For important figures: compare with an independent OCR system and check with rules (the lines must add up to the total).

## Speech

- **CTC, RNN-T** ([[seq2seq]]); **wav2vec 2.0, HuBERT**: self-supervision on audio.
- **Whisper**: mel spectrogram → encoder–decoder; 30 seconds of audio become 1,500 frames.
- **Neural codecs** (SoundStream, EnCodec, Mimi): turn audio into discrete tokens with **residual vector quantization**. That lets LLMs "speak": VALL-E, Moshi.
- **Omni**: hear, see and speak in one model (GPT-4o, Qwen-Omni with its Thinker–Talker design).

::code 4::

## Image generation and unified models

Latent diffusion (Stable Diffusion), **DiT** (a Transformer instead of a U-Net), flow matching. Models that unify understanding and generation: Transfusion, Show-o, Janus, BAGEL.

## Evaluation

VQA, MMMU, MathVista, ChartQA, DocVQA, OCRBench; visual hallucination: POPE, HallusionBench; video: Video-MME; speech: WER ([[tien-xu-ly]]).

> **Pitfall:** many visual benchmark questions can be answered **without looking at the image**. Always run a no-image baseline.

```quiz
Q: How many tokens does a 224×224 image give with 16×16 patches?
A: $(224/16)^2=196$.
Q: How does CLIP classify images without training?
A: It encodes each label as a sentence and picks the one whose embedding is closest to the image's.
Q: How does SigLIP's loss differ from CLIP's?
A: Each image–text pair is a binary classification with a sigmoid, instead of a softmax over the batch.
Q: How does residual vector quantization work?
A: The first codebook quantizes the signal and each later one quantizes the remaining error.
```
