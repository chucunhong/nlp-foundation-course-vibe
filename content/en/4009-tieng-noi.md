---
title: Speech: recognition, synthesis and real-time conversation
---
Audio is 16,000 numbers per second. Text is about 3 tokens per second. All of speech processing bridges that gap.

## From waveform to features

Cut 25 ms frames every 10 ms → Fourier transform → **mel** filters (dense at low frequencies, like the ear) → log. The result is an 80 × 100 image per second: the **log-mel spectrogram**. MFCCs were a further compression used in earlier days.

::code 1::

::play rvq::

## Phonetics on one page

- **Phonemes**: the smallest sound units that change meaning ("bat" versus "mat"). Written in **IPA**; for English, machines often use **ARPAbet** (*cat* = K AE T). **G2P** converts letters to phonemes.
- **Source and filter**: the vocal folds vibrate at **F0** (pitch) and its multiples; the mouth is a filter whose resonance peaks are called **formants** (F1, F2…). F0 decides how high the voice is, F1 and F2 decide the **vowel**.
- Vietnamese **tones** are mostly the **path** of F0 within a syllable, plus voice quality. In English, F0 carries stress and sentence intonation instead.
- **Cepstrum**: take the log spectrum and transform again to separate the filter (slowly varying) from F0 (rapidly varying). MFCCs keep the first part, that is, they keep the vowel and drop much of the pitch, a disadvantage for tonal languages.

::code 2::

::play vowel::

## Speech recognition (ASR)

| Generation | Idea | Streaming? |
|---|---|---|
| HMM-GMM → HMM-DNN | phonemes + lexicon + LM | yes |
| **CTC** (2006) | one symbol or blank per frame ([[seq2seq]]) | yes |
| **RNN-T / Transducer** | CTC + a network conditioned on text so far | yes, the standard on phones |
| **Attention enc–dec** (LAS, Whisper) | translate audio to text | hard; may hallucinate during silence |
| **Listening LLMs** | audio encoder + LLM | in progress |

**Conformer** = Transformer + convolution: attention sees far, convolution catches local detail. **wav2vec 2.0, HuBERT**: self-supervised. Graded by **WER** ([[do-do-phan-loai]]); for Vietnamese, report tone errors too.

## Speech synthesis (TTS)

Concatenating recordings → HMM → **WaveNet** (2016) → **Tacotron 2** + vocoder (HiFi-GAN) → **VITS** (end to end) → **LMs over audio codes** (VALL-E 2023: imitates a voice from 3 seconds) → flow matching (F5-TTS, CosyVoice). Grading: **MOS** (listeners rate 1–5), an ASR's WER on the synthetic speech, speaker similarity.

## Neural codecs: turning audio into tokens

**Residual VQ** (SoundStream, EnCodec, Mimi): quantize, then quantize the **residual**, for several levels. 8 levels × 1024 codes × 75 frames/s = 8 × 10 bits × 75 = **6 kbit/s**.

::code 3::

::more A fully open example: Qwen3-TTS::

**A fully open example: Qwen3-TTS** ([2601.15621](https://arxiv.org/abs/2601.15621)). The hard part of real-time TTS is having 16 levels of codes per frame: generating all 16 in turn is slow. The solution: the main LLM predicts only **level 0** (which carries meaning), and a small module predicts the other 15 levels (acoustic detail) of that frame. At 12.5 frames per second the main LLM needs only 12.5 steps per second of audio instead of $12.5\times16=200$. The decoder is a convolutional network that **looks only backwards**, so playback can start from the first frame: the authors report about 0.1 seconds.

There are two ways to imitate a voice: squeeze the sample into **one vector** (fast), or put the whole sample with its transcript in the context (keeps the rhythm better). Three seconds of audio are enough, so ask the speaker for permission, and do not use a voice as a password.

::end::

## Other speech tasks

| Task | Question | Metric |
|---|---|---|
| **VAD** | is anyone speaking now? | miss and false-alarm rates |
| **Wake word** | was that "Hey …"? a tiny, always-on model | false alarms per hour at a given miss rate |
| **Diarization** | who spoke when? segment → voice embeddings (x-vector, ECAPA) → clustering | **DER** = (missed + false alarm + wrong speaker) ÷ total speech time |
| **Speaker verification** | is it really this person? cosine against a threshold | **EER**: where false accepts equal false rejects |
| **Adding an LM to ASR** | choose what sounds right **and** reads well | *shallow fusion*: add $\lambda\log P_{LM}$ during beam search; *rescoring*: re-rank the n best |

**DER by hand:** a meeting has 600 seconds of speech; 18 missed, 12 false alarms, 30 given to the wrong speaker: $60/600=10\%$.

::more DER is not enough::

DER measures only *time*, not words, and depends heavily on how people marked the silences. [Mistral](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) shows that merely merging neighbouring segments of one speaker improves DER, although the model has not improved at all. **cpWER** measures words: join everything each speaker said, try **every matching** of speaker labels, and keep the lowest WER.

::code 4::

Two words given to the wrong speaker count as four errors: extra for one, missing for the other.

::end::

::more Context biasing::

**Context biasing**: names of drugs, people and brands cannot be spelled from sound alone. Give the model a word list before it listens, for example in the decoder's prompt. Measure the downside too: listed words written down although **nobody said them**.

::end::

::more A good WER can still send you the wrong way::

[One study](https://www.together.ai/blog/how-speech-models-fail) had 78 people read San Francisco street names: 15 leading models got **39%** wrong on average, and speakers whose first language is not English fared 18 points worse. WER counts all words equally, so one wrong name drowns among hundreds of right words. Measure the **words that matter** (names, numbers, addresses) separately, and measure **each group of speakers** separately. Their cheap remedy: let a multilingual TTS read the street names with a foreign accent to create under 1,000 training samples, which cut errors by up to 60%.

::end::

::more Scoring by accent::

A model that hears audio directly can transcribe perfectly and still judge the speaker unfairly. [Srivastava 2026](https://arxiv.org/abs/2612.35377) (EMNLP Outstanding Paper) tested six models on five English accent groups: several gave Chinese- and Nigerian-accented speakers lower delivery scores **regardless of content**. In three widely used models, the further an accent was from American English, the lower the score. Before using such a model for interviews or oral exams, have the **same content** read in several accents and compare the scores.

::end::

## Voice assistants

**Cascade**: VAD → ASR → LLM → TTS. Each block is easy to fix and strong LLMs can be used, but intonation is lost and latency adds up. **End to end**: the model hears and speaks in audio tokens (GPT-4o, Moshi, Qwen-Omni). **Full duplex**: listens while speaking and handles interruptions and "uh-huh".

**Latency budget:** people wait about 200 ms for each other. A cascade: end-of-turn detection 200–500 ms + ASR 100 + first LLM token 300 + TTS 150 ≈ 0.8–1 second. To cut it: stream overlapping stages, predict the end of turn, use filler phrases.

> **Safety:** cloning a voice needs only seconds of audio. Always obtain consent, mark synthetic audio, and never use a voice as a password.

```quiz
Q: Why use the mel scale?
A: It splits frequency finely at the low end and coarsely at the high end, like the sensitivity of the human ear.
Q: How does residual VQ beat one large codebook?
A: Each level encodes only the residual, so a few small codebooks reach an enormous number of combinations without storing and learning millions of codes.
Q: State the trade-off between cascaded and end-to-end assistants.
A: Cascades are controllable and can use strong LLMs but lose intonation and accumulate latency; end-to-end is more natural but harder to fix and inspect.
```
