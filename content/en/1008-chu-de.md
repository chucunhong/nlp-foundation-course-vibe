---
title: Topic models: pLSA, LDA, NMF, BERTopic
---
You have 100,000 unlabelled articles. What are they about? Topic models answer by treating each document as a **mixture of topics** and each topic as a **distribution over words**.

## LDA's generative story

To write document $d$:

1. Draw topic proportions $\theta_d\sim\text{Dirichlet}(\alpha)$, say 70% sport, 30% economy.
2. For each position: draw a topic $z\sim\theta_d$, then a word $w\sim\phi_z$, where $\phi_k\sim\text{Dirichlet}(\beta)$.

Training runs the story backwards: see words, infer $\theta,\phi$. A small $\alpha$ makes each document focus on few topics; a small $\beta$ makes each topic focus on few words.

## Gibbs sampling: every word re-chooses its topic

Take one word out at a time and reassign it with probability

$$P(z=k\mid\cdot)\propto\underbrace{(n_{d,k}+\alpha)}_{\text{this document likes }k}\cdot\underbrace{\frac{n_{k,w}+\beta}{n_k+V\beta}}_{\text{topic }k\text{ likes word }w}$$

::math::
**Meaning.** $n_{d,k}$: how many words of this document already belong to topic $k$. $n_{k,w}$: how often topic $k$ holds word $w$; $n_k$ is the topic's total. $\propto$ means "proportional to": compute every $k$, then divide by the total.

**Why.** A word should follow the topic that **both its document and the word itself** like, so the two preferences are multiplied. $\alpha,\beta$ are imaginary counts that keep unseen events from having probability 0.

**Example.** The word "goal" in a text with 8 sports words and 2 economics words. "goal" is 50 of 1,000 sports words and 1 of 1,000 economics words. With $\alpha=0.1$, $\beta=0.01$, $V=1{,}000$: 0.401 against 0.0021, so 99.5% sports.
::endmath::

Words gradually gather into groups, with no gradients at all. The corpus below mixes football and banking news.

::code 1::

::play topics::

The last document covers both subjects, so it can receive a mixed proportion; hard clustering (k-means) cannot express that.

## Relatives

| Name | What changes |
|---|---|
| LSA (1990) | plain SVD; components can be negative and are hard to interpret |
| pLSA (1999) | like LDA without the Dirichlet prior; overfits easily |
| LDA (2003) | adds the prior |
| NMF | non-negative matrix factorization; fast, clear topics |
| HDP | infers the number of topics |
| CTM, STM, DTM | correlated topics; covariates; topics that change over time |
| ProdLDA, ETM | trained as a VAE; built on word embeddings |
| Top2Vec, **BERTopic** | sentence embeddings → UMAP → HDBSCAN → c-TF-IDF keywords |
| TopicGPT | an LLM proposes and assigns topics |

## Evaluation

**Coherence** ($C_{NPMI}$, $C_V$): do a topic's top words tend to occur together? **Diversity**: do topics use different words? Low perplexity does **not** mean topics make sense to readers (Chang et al., 2009).

```quiz
Q: What does a small $\alpha$ do in LDA?
A: Each document concentrates on fewer topics.
Q: Which two forces are multiplied in the Gibbs formula?
A: How much this document already uses topic $k$, and how much topic $k$ uses word $w$.
Q: How does LDA differ from k-means?
A: LDA gives each document a mixture of topics; k-means puts each document in exactly one cluster.
Q: How does BERTopic get keywords for a cluster?
A: c-TF-IDF: merge all documents of a cluster into one large document, then compute TF-IDF across clusters.
```
