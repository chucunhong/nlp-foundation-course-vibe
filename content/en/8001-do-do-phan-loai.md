---
title: Metrics for classification, tagging and calibration
---
A metric is the question you ask a model. Ask the wrong one and a beautiful number means nothing. A fraud detector that always says "no" gets 99% accuracy when 1% of cases are fraud.

## The confusion matrix

| | Predicted yes | Predicted no |
|---|---|---|
| **Actually yes** | TP | FN (miss) |
| **Actually no** | FP (false alarm) | TN |

$$P=\frac{TP}{TP+FP}\qquad R=\frac{TP}{TP+FN}\qquad F_\beta=(1+\beta^2)\frac{PR}{\beta^2P+R}$$

::math::
**Meaning.** $P$ (precision): of the times it says "yes", what share is right? $R$ (recall): of the real cases, what share is caught? $F_\beta$ merges both; $\beta$ says how much more recall matters than precision.

**Why.** $F$ is a **harmonic** mean, which is pulled towards the smaller number. Nobody can score high by excelling at one side and ignoring the other.

**Example.** A filter reports only the single most certain case out of 50: $P=1$, $R=0.02$. The ordinary average is 0.51, which sounds passable. $F_1=\frac{2\cdot0.02}{1.02}=0.04$: the truth, nearly useless.
::endmath::

**By hand:** TP 30, FP 10, FN 20, TN 940. $P=0.75$, $R=0.6$, $F_1=\frac{2\cdot0.45}{1.35}=0.667$, accuracy 0.97. $F_2$ favours recall (medicine), $F_{0.5}$ favours precision (spam blocking).

::math::
**Meaning.** $F_\beta=\frac{(1+\beta^2)PR}{\beta^2P+R}$. $\beta$ says how many times more important recall is than precision: $\beta=1$ equal, $\beta=2$ leans to recall, $\beta=0.5$ to precision.

**Why.** Missing a sick person is worse than a false alarm; blocking an important email is worse than letting one spam through. One formula with a knob $\beta$ lets you state which mistake you fear more.

**Example.** Again $P=0.75$, $R=0.6$. $F_2=\frac{5\cdot0.45}{4\cdot0.75+0.6}=0.625$, pulled towards the low recall. $F_{0.5}=\frac{1.25\cdot0.45}{0.25\cdot0.75+0.6}=0.714$, close to precision.
::endmath::

::play threshold::

## Many classes: micro, macro, weighted

- **Micro**: add TP/FP/FN over classes, then compute. For single-label problems it equals accuracy exactly.
- **Macro**: compute F1 per class, then average; a rare class counts as much as a common one.
- **Weighted**: average weighted by class size.

Always state which one you report.

## With imbalanced classes

- **MCC**: the correlation coefficient of the 2×2 matrix, from −1 to 1, using all four cells.
- **Balanced accuracy**: mean recall over classes.
- **ROC-AUC**: the probability that a positive scores above a negative. Easily looks good when positives are very rare.
- **PR-AUC / Average Precision**: sensitive to false alarms; the random level equals the positive rate.

::code 1::

## Calibration: does 80% mean right 80% of the time?

- **ECE**: bin by confidence, then take the weighted average of $|\text{accuracy}-\text{confidence}|$.
- **Brier**: $\frac1N\sum(p-y)^2$. **Log loss**: punishes confident mistakes severely. Both are *proper scoring rules*: honesty is optimal.
- Fixes: **temperature scaling** (divide logits by one $T$ learned on validation data), Platt, isotonic.

::math::
**Meaning.** $p$ is the probability the model states and $y$ the truth (1 or 0). Brier averages the squared distance between them. Log loss averages $-\log$ of the probability given to what happened.

**Why.** We need a score where **stating your true belief pays best**, otherwise a model learns to exaggerate. Squaring achieves this; the absolute value does not.

**Example.** An event really happens 70% of the time. Say 0.7: average Brier $0.21$. Say 1: $0.30$. Say 0.5: $0.25$. For log loss when wrong: saying 60% costs 0.92, saying 99% costs 4.6.
::endmath::

::code 2::

Accuracy is unchanged while confidence is fully repaired: temperature does not alter the order.

**Selective prediction**: let the model abstain when unsure; plot risk against coverage. **Conformal prediction**: return a *set* of answers containing the right one with probability ≥ 90%, guaranteed when the data are exchangeable.

::more Conformal prediction: ask for a guarantee instead of trusting the number::

The idea: take a calibration set with known answers and measure how "strange" the true answer usually looks to the model. For a new question, keep **every** answer that is no stranger than that threshold. The model need not be calibrated; new questions only have to follow the same distribution as the calibration ones.

::code 3::

The model claims 0.81 and is right 0.55 of the time, yet the answer sets contain the truth close to 90% of the time as promised (about 1 point off because the calibration set is finite). The larger the set, the less the model knows, which gives a rule you can use at once: **one answer, act; several answers, hand it to a person**. Note that the guarantee is an average over all questions, not a promise for each one, and it does not apply separately to the "one answer" group.

Two new uses from EMNLP 2026:

- **Multi-agent debate** ([Wang 2026](https://arxiv.org/abs/2604.07667)): agents agreeing does not mean they are right. Pooling their probabilities and applying conformal prediction at the 95% level, the authors flag 81.9% of the cases where the whole group agreed on a wrong answer. They also say plainly that simple probability thresholds catch nearly as many; what is gained is the guarantee.
- **Cutting reasoning traces** (CROP, [Cheung 2026](https://arxiv.org/abs/2605.30085)): keep the longest opening stretch whose chance of containing an error stays under the allowed level, and send the rest for repair.

::end::

## Sequence tagging, parsing, speech

- **NER**: F1 over **whole spans**: correct boundaries and correct type. Token accuracy is always inflated because most labels are O.
- **Syntax**: UAS (right head), LAS (right head and label).
- **Coreference**: MUC, B³, CEAF; CoNLL F1 averages the three.
- **Speech**: WER $=\frac{S+D+I}{N}$, which can exceed 100%; CER for characters.

## Agreement between annotators

$$\kappa=\frac{p_o-p_e}{1-p_e}$$

::math::
**Meaning.** $p_o$ is how often two people **really** agree, $p_e$ how often they would agree **by luck**. $\kappa$ is the agreement beyond luck: 1 is a perfect match, 0 is no better than coin tosses.

**Why.** Subtracting $p_e$ on top removes the lucky part. The denominator $1-p_e$ is the largest possible gain over luck; dividing by it makes the scale end at 1.

**Example.** Both cases agree 90%. Labels split 50/50: $p_e=0.5$, $\kappa=0.4/0.5=0.8$, very good. Labels split 90/10: $p_e=0.82$, $\kappa=0.44$, because most of the agreement came for free.
::endmath::

**By hand:** two people agree 90% of the time but both say "yes" 90% of the time: $p_e=0.9^2+0.1^2=0.82$, $\kappa=\frac{0.08}{0.18}=0.44$. For more people: Fleiss, **Krippendorff's α** (handles missing labels). Human agreement is the reference level for models.

::more Writing annotation guidelines in five steps::

A low $\kappa$ usually does not mean poor annotators; it means the **label definitions are vague**. The common process ([a practical guide](https://github.com/center-for-threat-informed-defense/tram/wiki/Data-Annotation-Best-Practices-Guide)):

1. **Define** each label, with positive examples, *near misses that do not count*, and hard cases.
2. **Pilot**: 2–3 people label the same 50 or so examples **independently**.
3. **Measure, then look at disagreements** for each pair of labels. If two labels keep being confused, merge them or spell out the boundary. Revise the guidelines and try again.
4. **Label for real**, with a small shared portion to detect anyone drifting from the guidelines.
5. **Adjudicate** disagreements with a third person, and **keep each person's original label**.

[A survey of 591 dataset papers](https://arxiv.org/abs/2307.08153) judged the quality management of about 30% to be subpar. When an LLM does the labelling the process is identical: the prompt is the guideline, and people must still label a portion for comparison ([[llm-judge]]).

::end::

```quiz
Q: Why can 99% accuracy be useless?
A: When one class makes up 99%, always predicting it scores 99% while detecting nothing.
Q: How do macro-F1 and micro-F1 differ?
A: Macro gives every class equal weight; micro pools all decisions, so common classes dominate.
Q: Does temperature scaling change accuracy?
A: No. Dividing all logits by the same positive number keeps the ranking; only confidence changes.
Q: Two people agree 90% yet kappa is only 0.44. Why?
A: Most of that agreement is expected by chance, because both nearly always pick the same common label.
```
