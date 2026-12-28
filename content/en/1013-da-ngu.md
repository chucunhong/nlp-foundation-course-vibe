---
title: Multilingual NLP, with Vietnamese as the example
---
There are about 7,000 languages, but most web text comes from a few dozen. This lesson covers carrying ability over to languages with little data, using Vietnamese as the example.

## What is special about Vietnamese?

- **Isolating**: words do not inflect; grammar lies in word order and function words ("đã", "đang", "sẽ" for tense).
- **Spaces separate syllables, not words**: "học sinh học sinh học" = student | studies | biology. **Word segmentation** is needed: VnCoreNLP, underthesea, pyvi, RDRSegmenter.
- **Tone marks and diacritics**: Unicode has two ways of writing the same letter. Always normalize to **NFC**. Two tone-placement styles, "hòa" and "hoà", also need unifying.
- **Missing diacritics, abbreviations, teen slang**: "ko", "dc", "j".
- **Dialects**: "mô, tê, răng, rứa". Models good at standard text can drop clearly on dialects (VialectBench 2026).
- **Code-mixing** with English: "check mail giúp mình".

::code 1::

::play unicode::

The second sentence is split wrongly because the model knows only word frequency: "học_sinh" is more common than "sinh_học". Getting it right needs context, such as bigrams, a CRF ([[hmm-crf]]) or a neural network.

Without diacritics six different words collapse into one, so search should index both forms and prefer matches with diacritics.

## The tokenizer tax

A tokenizer trained mostly on English cuts Vietnamese into more pieces: **costlier, slower, shorter effective context**. The example below is an extreme case (BPE trained purely on English); today's multilingual tokenizers do much better, but measure on your own text before choosing a model.

::code 2::

## Transfer across languages

- **mBERT, XLM-R, mT5**: one encoder for 100 languages. Fine-tune in English and it works in Vietnamese (**zero-shot cross-lingual**), because languages share a hidden space.
- **Translation**: translate-train, translate-test; bitext mining with LASER and LaBSE; **NLLB** for 200 languages; **back-translation** makes parallel data from monolingual text.
- **Continued pretraining** (CPT) on native data, adding tokens, then SFT and RL. A recent example: VAI-1.3 (December 2026), built from Nemotron 3 Super 120B.
- **Risks**: forgetting English; machine-translated data carries "translationese"; translated benchmarks miss culture.

**How is transfer measured?**

| Set | What it measures | Coverage | Vietnamese |
|---|---|---|---|
| XNLI | sentence inference, translated from English | 15 languages | yes |
| XQuAD, MLQA | extractive reading comprehension | 11 and 7 languages | yes |
| XCOPA | everyday cause and effect | 11 languages | yes |
| TyDi QA | questions **written natively** in each language | 11 languages | no |
| MGSM | 250 GSM8K problems translated by hand | 10 languages | no |
| Belebele | **parallel** multiple-choice reading | 122 variants | yes |

A parallel set (same questions, different languages) lets you compare two languages directly. A natively written set is closer to real use, but scores across languages are not comparable.

::more Can a translated benchmark replace a native one?::

[Thellmann 2026](https://arxiv.org/abs/2610.38788) ran 29 models on both machine-translated MMLU and native exams in five Nordic and Baltic languages. Translated MMLU predicted **curriculum-based** exams (general knowledge) fairly well. For **knowledge specific to Sweden** it added nothing statistically significant. For Vietnamese this suggests that translated MMLU measures reading ability and general schooling, not knowledge of Vietnam.

::end::

::more Dialects pay a tax too::

[The Dialect Tax](https://arxiv.org/abs/2608.24952) compares English sentences with the same meaning in different dialects. Gaps appear at **every stage**: tokenizer, pretraining, reward model and inference. Even a character-level tokenizer does not remove them. Fixing one stage is therefore not enough; measure each dialect separately.

::end::

::more Does learning another language change the first one?::

Yes. [Mukherjee 2026](https://arxiv.org/abs/2608.26576) trained 40 matched models that differ only in the second language: the positions of English concepts shift by more than random seeds explain, most clearly in the middle layers.

::end::

## Vietnamese resources

| Type | Names |
|---|---|
| Encoders | PhoBERT, ViSoBERT, ViDeBERTa |
| Seq2seq | ViT5, BARTpho |
| LLMs | PhoGPT, VinaLLaMA, Vistral, SeaLLM, Sailor, GreenMind (reasoning, GRPO), VAI |
| Reading, NLI | UIT-ViQuAD, ViNLI, ViLegalNLI |
| Translation | PhoMT (3 million Vietnamese–English pairs) |
| Speech | PhoWhisper (recognition), F5-TTS Vietnamese fine-tunes (synthesis) |
| LLM evaluation | VMLU, ViLLM-Eval, VLegal-Bench, **V-Bench**, **THPT-Ladder** |
| Understanding suite | VLUE |
| Retrieval | Zalo Legal, VN-MTEB, BKAI bi-encoder, AITeamVN Vietnamese_Embedding |
| Community | VLSP (yearly shared tasks), underthesea |

Use this as a lookup list; check licences and update dates before relying on anything.

::more V-Bench: reading a Vietnamese leaderboard::

[V-Bench](https://vneconomy.vn/techconnect/vinuni-ra-mat-bo-cong-cu-danh-gia-nang-luc-ai-danh-cho-tieng-viet.htm) (VinUni, July 2026) has more than 40,000 questions and tasks, including implicit culture and northern, central and southern dialects, which translated benchmarks cannot measure. The first round published scores for 15 models.

Read it with the questions from [[benchmark]]: who wrote the test, and whose models take part? [The press reported](https://cafef.vn/vinuni-cong-bo-xep-hang-ai-cua-ty-phu-pham-nhat-vuong-dung-tren-chatgpt-va-gemini-o-1-chi-so-188260706222217467.chn) that the top model of the first round belongs to Vingroup, the group that founded VinUni. That does not show the result is wrong, but it is a reason to check again on your own questions.

::end::

::more Marked like Vietnam's graduation exam: same accuracy, different score::

Since 2025, Part II of the exam has four true/false statements per question. Getting 1, 2, 3 or 4 right earns 0.10, 0.25, 0.50 or 1.00 points. Three right earns only **0.50**, not 0.75. The three candidates below all get 80% of the statements right:

::code 3::

Scores range from 0.60 to 0.80 only because the mistakes are **spread out or clumped**. [THPT-Ladder](https://arxiv.org/abs/2608.18336) (2026) grades LLMs by exactly this rule on 632 items from 21 official exams. On the 2025 History exam, Qwen3.5-27B falls from the 90th to the 77th percentile among more than 480 thousand candidates merely by changing the marking. The general lesson: when your job needs **every part to be right**, do not report average accuracy.

::end::

```quiz
Q: Why normalize to NFC before processing Vietnamese?
A: The same letter can be encoded by different Unicode sequences; without normalization both comparison and counting go wrong.
Q: What harm does the tokenizer tax do?
A: The same content costs more tokens, so it is pricier, slower and leaves less usable context.
Q: What is zero-shot cross-lingual transfer?
A: Fine-tuning in one language and using the model directly in another thanks to shared multilingual representations.
```
