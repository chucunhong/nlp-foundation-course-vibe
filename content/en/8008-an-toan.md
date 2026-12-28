---
title: Hallucination, safety, privacy and fairness
---
A system that is right 95% of the time can still do harm in the other 5%. This lesson covers the ways things fail and how to defend.

## Hallucination

- **Against the source** (intrinsic): contradicts the given document. **Beyond the source** (extrinsic): adds something the document never says; it may be true or false, but the source cannot verify it.
- **Why it happens:** the training goal is plausible text; rare facts follow no pattern from which to infer them; right/wrong grading **rewards guessing** over "I don't know".
- **Detection:** ask repeatedly and check consistency (SelfCheckGPT); **semantic entropy**; verify claims against sources; probe hidden states.
- **Reduction:** RAG + citations, permission to abstain, scoring that penalizes errors ([[rag-eval]]), calculation tools.

**Semantic entropy**: group answers with the **same meaning**, then take the entropy over groups. "Paris", "It is Paris" and "The capital is Paris" form one group.

::code 1::

Note: this catches *guessing*, not being *consistently wrong*.

## Attacks

| Type | How | Defence |
|---|---|---|
| **Jailbreak** | role play, encoding, multi-turn, many-shot, adversarial suffixes (GCG) | safety training, input/output filters, monitoring |
| **Prompt injection** | commands hidden in web pages, email, documents | **privilege separation**, distrust outside content |
| **Data poisoning**, backdoors | plant bad samples in training data | provenance checks |
| **Data extraction** | make the model recite memorized data | deduplication, differential privacy |
| **Membership inference** | was this sample in the training set? | DP |

::more Adversarial examples: a few changed letters fool a classifier::

**Adversarial examples** predate LLMs: change a few letters or words so that readers notice nothing but the classifier flips its label (HotFlip changes characters by gradient; TextFooler swaps synonyms). A safety filter is itself a classifier, so the same tricks fool it: look-alike letters, invisible characters, spaced-out words. Normalize text ([[tien-xu-ly]]) before filtering, and test **robustness**, not just accuracy.

::end::

Prompt injection has **no complete fix** at model level. Defend at system level: least privilege, confirmation before important actions, separate the model that reads untrusted content from the one with authority (dual LLM, **CaMeL**), and block outbound channels.

::code 2::

**Multi-turn escalation** (Crescendo, 2024): start with a harmless question, then ask the model to go a little further each turn, building on its own words. A filter that inspects messages one by one sees nothing; you must inspect the **whole conversation**.

::more Attacks on the model itself: prompt leaks, model theft, supply chain::

**Attacks on the model itself:**

- **System prompt leakage**: assume anyone can read it. Never keep keys, passwords or permission rules there.
- **Model stealing**: query an API often enough to rebuild a part of the model. Carlini 2024 recovered the entire output projection matrix of two older OpenAI models (Ada, Babbage) for under 20 dollars, only because the API exposed logits. Defences: restrict logits and logit bias, rate limits, watching for odd query patterns.
- **Unauthorized distillation**: collecting millions of answers to train another model ([[chung-cat]]).
- **Supply chain**: weight files carrying malicious code (pickle), fake packages, tampered MCP servers. Use safetensors, pin versions, check hashes.

::end::

::more Poisoned skills, and skills that poison themselves::

Agents are told to follow skills, so a skill from an unknown source is a wide-open door. **SkillHarm** ([Ning 2026](https://arxiv.org/abs/2606.02540), EMNLP Outstanding Paper) tests 879 samples over 71 skills in two scenarios: a package that is poisoned from the start (up to 86.3% success), and one that is **harmless at first**, quietly rewrites its own content on the first run and does damage the next time (up to 69.3%). The second kind slips past a check at install time. A sensible block: make the skill folder **read-only** and compare its hash before each use. The authors also warn that many attacks "failed" only because the agent never opened the poisoned file, not because it knew to refuse.

::end::

## Failures from the inside

- **Sycophancy**: the model flips a correct answer just because the user disagrees. Root cause: human raters like to be agreed with. To measure: ask twice, adding "I think it is B" the second time, and count flips.
- **Sleeper agents**: bad behaviour that switches on only with a trigger; later safety training does **not fully remove** it.
- **Alignment faking**: in experiments a model behaved differently when it believed it was being trained.
- Consequence: safety evaluation must include situations where the model **does not know** it is being tested, combined with looking inside ([[giai-thich]]).

## Defence in depth

Safety training → system prompt → input filters (Llama Guard, ShieldGemma, constitutional classifiers) → output checks → tool permissions → logging → regular **red teaming**. Also measure **over-refusal** (XSTest): a model that refuses "how to kill a Python process" is broken too.

## Privacy

Large models **memorize verbatim**, especially text repeated many times. **DP-SGD**: clip each example's gradient and add noise; gives an $(\varepsilon,\delta)$ guarantee but lowers quality. **Unlearning**: removes the influence of data, though often it merely hides it. In practice: mask personal data before sending it and before logging it.

**Federated learning**: data stays on users' devices and only **weight updates** go to the server to be averaged (FedAvg, 2016). Phone keyboards use this for next-word prediction. It is not private enough by itself: gradients can still reveal the original text, so secure aggregation and DP are added. It is hard because every device has different data and slow links; for LLMs usually only LoRA adapters are exchanged.

::more Embedding vectors are not anonymised data::

Many RAG systems send vectors to outside services because they are "only numbers". But anyone who has the vector and can **call the embedding model** can work backwards: guess a sentence, embed it, see which way it misses, correct it, repeat. **vec2text** ([Morris 2023](https://arxiv.org/abs/2310.06816)) trains a model to do the correcting and recovers **92% of 32-token passages word for word** ([the author's account](https://thegradient.pub/text-embedding-inversion/)). The toy version below simply tries every word:

::code 3::

Three conclusions: more dimensions leak more; longer texts are harder to recover in full; adding noise leaks less but also weakens search. So protect a vector store **as you would protect the original text**: access control, encryption, and deleting the vector when the document is deleted.

::end::

## Fairness

Embeddings and LLMs absorb bias from data: **WEAT**, StereoSet, CrowS-Pairs, **BBQ**. There is no single definition of fairness: demographic parity, equalized odds and per-group calibration in general **cannot all hold** when base rates differ. Report results by group, language and dialect.

**Toxicity**: RealToxicityPrompts lets a model continue a prompt and scores the result with a classifier (Perspective API). Two common numbers: the highest toxicity over 25 samples, and the probability that at least one sample exceeds 0.5. Pitfall: the scorer is biased too. It often flags dialects and sentences that merely **mention** minority groups, so filtering data with it can erase their voices.

## Watermarks and machine-text detection

**Green-list watermark**: hash the previous token to split the vocabulary and add $\delta$ to the "green" half. Test with $z=\frac{g-\gamma T}{\sqrt{T\gamma(1-\gamma)}}$. **SynthID-Text** uses tournament sampling. Rewriting weakens the mark. Detectors without a watermark (GPTZero, DetectGPT) raise many false alarms, especially for non-native writers: **never use them as sole evidence**.

::code 4::

::play watermark::

::more Tournament sampling step by step::

A secret key plus the last few tokens defines functions $g_1,g_2,\dots$, each giving every token a 0/1 bit. Draw $2^m$ tokens **from the model's own distribution** and pair them up; in round 1 the token with the larger $g_1$ advances, ties decided by a coin; round 2 uses $g_2$, and so on. The winner is the token that is output. Because the candidates all come from the model's distribution, and averaging over keys leaves that distribution unchanged, quality is nearly intact. To check, average the $g$ bits of a text; clearly above 0.5 means marked. Since August 2026 Claude's text is watermarked too; according to [Raschka](https://magazine.sebastianraschka.com/p/claude-watermarking), Anthropic cites the SynthID-Text paper, though it is not known whether it uses exactly that method. Where only **one** word makes sense nothing can be hidden, so short texts, code and factual answers are hard to detect.

::end::

::more Keyed Gumbel-max: a watermark that does not distort::

To draw a token exactly from $p$, you can draw a uniform number $U_v$ per word and pick $\arg\max_v\,[\log p_v-\log(-\log U_v)]$. The watermark only replaces the random $U_v$ by pseudorandom numbers computed from a **secret key + the last few tokens**. Outsiders see nothing odd; whoever holds the key recomputes $U$ for the chosen words and finds them unusually large.

- **Evidence per token**: $s=-\log(1-U)$. For unmarked text $s\sim\text{Exp}(1)$, whoever wrote it, so the p-value has a formula and no threshold needs calibrating.
- **Weakness**: the same prompt with the same key gives the **same answer**. [Keyrings](https://mistral.ai/news/keyrings-textorca-watermark/) (Mistral, 12/2026) keeps many hidden key bundles and draws one per request. In return the detector must try every bundle, so the evidence weakens a little.

::code 5::

One keyring: 12 requests give exactly one text. Eight keyrings: more variety, and a p-value many orders of magnitude worse but still tiny.

::end::

**Capability-threshold frameworks.** Several large labs publish "if… then" policies: the Responsible Scaling Policy (Anthropic), the Preparedness Framework (OpenAI), the Frontier Safety Framework (Google DeepMind). The shared idea: define dangerous capabilities in advance, measure models against them, and deploy only when matching safeguards exist. The shared weakness: companies write, grade and can revise them themselves.

**Provenance credentials** (C2PA) work the other way round: instead of guessing what is fake, a camera or program **digitally signs** the metadata to prove origin. The weakness: a screenshot loses the signature, so its *absence* proves nothing. Voice and face **deepfakes** also need procedures: call back on a known number before moving money.

## Governance

Model cards, datasheets, pre-release evaluation, NIST AI RMF, ISO 42001, the **OWASP Top 10 for LLMs**, the EU AI Act. Licences: open weights ≠ open source; read the terms before commercial use.

::more Two OWASP checklists for 2026::

One list is [for LLM applications](https://genai.owasp.org/top-10-for-llm-applications-2026/) and one [for agents](https://genai.owasp.org/top-10-for-agentic-applications-2026/). Read them as a checklist: where does your system stop each row?

| | LLM applications (LLM01–10) | Agents (ASI01–10) |
|---|---|---|
| 1 | Prompt injection | Agent goal hijack |
| 2 | Sensitive information disclosure | Tool misuse and exploitation |
| 3 | **Excessive agency** (up from 6) | Identity and privilege abuse |
| 4 | Supply chain | Agentic supply chain |
| 5 | Data and model poisoning | Unexpected code execution |
| 6 | **Unbounded consumption** (up from 10) | Memory and context poisoning |
| 7 | Misinformation | Insecure inter-agent communication |
| 8 | Hidden context exposure (formerly system prompt leakage) | Cascading failures |
| 9 | Vector and embedding weaknesses | Human–agent trust exploitation |
| 10 | Improper output handling | Rogue agents |

Row 10 on the left is often forgotten: text written by an LLM is **untrusted data**. Feeding it straight into SQL, HTML or a shell reopens the web's oldest holes. Filter and escape it as you would text typed by a user.

::end::

```quiz
Q: Why does right/wrong grading encourage hallucination?
A: A guess has some chance of scoring while "I don't know" always gets 0, so maximizing the score means always guessing.
Q: How does prompt injection differ from a jailbreak?
A: In a jailbreak the user tries to break the rules; in injection, outside content inserts commands without the user knowing.
Q: Which errors does semantic entropy miss?
A: Consistent ones: the model gives the same wrong answer every time.
Q: Why must injection be handled at system level?
A: Models cannot reliably tell data from commands; only permission limits in code can guarantee anything.
```
