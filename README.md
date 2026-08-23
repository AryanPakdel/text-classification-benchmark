# Emotion Classification: Five Approaches Benchmarked

Comparing task-specific models, frozen embeddings, similarity-based methods and
generative prompting on 6-class emotion classification.

## Setup

- **Dataset:** [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) — tweets labelled with one of six emotions
- **Splits:** 5,000 train / 2,000 test, shuffled with `seed=42`
- **Class balance:** joy 33.5%, sadness 29.2%, anger 13.5%, fear 12.1%, love 8.2%, surprise 3.6%
- **Headline metric:** macro-F1

Macro-F1 rather than accuracy, because the dataset is imbalanced. A model that
only ever predicts `joy` scores 33.5% accuracy but 0.086 macro-F1 — accuracy is
dominated by the two largest classes and hides total failure on the rest.

## Results

| Method | Macro-F1 | Accuracy | Labelled examples used |
|---|---|---|---|
| Majority baseline | 0.086 | 0.348 | — |
| Zero-shot cosine similarity | 0.435 | 0.500 | 0 |
| Embedding centroids | 0.466 | 0.519 | 5,000 |
| Embeddings + logistic regression | 0.564 | 0.677 | 5,000 |
| Flan-T5-base prompting | 0.644 | 0.698 | 0 |
| **Off-the-shelf classifier** | **0.699** | **0.841** | **0** |

![method comparison](results/method_comparison.png)

**Methods.** Embeddings are `all-mpnet-base-v2` (frozen — the encoder is never
updated). The off-the-shelf classifier is `j-hartmann/emotion-english-distilroberta-base`.
Zero-shot embeds a written description of each emotion and classifies by cosine
similarity; centroids replace those descriptions with the mean embedding of each
class's training examples.

## Key findings

### 1. The two best methods used no labelled training data

A downloaded classifier (0.699) and a prompted Flan-T5-base (0.644) both beat a
logistic regression trained on 5,000 labelled examples (0.564).

The gap is **representation, not classification**. Both winning methods were
trained end-to-end for emotion, so their internal representations separate these
classes directly. The embeddings+logreg pipeline rents a general-purpose encoder
and fits a linear layer on top — and a linear boundary cannot recover structure
the frozen encoder did not encode.

### 2. The two zero-label methods fail in opposite ways

`j-hartmann` has no `love` class. Its F1 on love is **exactly 0.000** — 159 test
examples are unreachable by construction, and 75% of them land in `joy`. On the
five classes it *can* express it averages 0.839 F1; the reported 0.699 macro-F1
is that average dragged down by one structural zero.

Flan-T5 covers all six classes (love F1 = 0.487) at a cost of 0.055 macro-F1.

| | love F1 | macro-F1 |
|---|---|---|
| Off-the-shelf | 0.000 | 0.699 |
| Flan-T5 | 0.487 | 0.644 |

So the recommendation is conditional, not absolute: if `love` must be
distinguished from `joy`, Flan-T5 is the better choice despite the lower
headline number. If it can be folded in, the off-the-shelf model wins on
accuracy and speed.

This also suggests a hybrid worth testing: the love→joy confusion is highly
consistent, so a small dedicated classifier splitting the off-the-shelf model's
`joy` predictions could recover the missing class without giving up its accuracy
elsewhere.

### 3. 5,000 labels bought almost nothing over zero

Embedding centroids (0.466) and zero-shot similarity (0.435) are *mechanically
identical* — six reference vectors, cosine similarity, argmax. The only
difference is where the reference vectors come from:

- **centroids:** the mean of 5,000 labelled training embeddings
- **zero-shot:** the embedding of six sentences written by hand

5,000 labels bought 0.03 macro-F1. The bottleneck is the shared embedding space,
not the quality of the reference points.

### 4. Class priors explain the recall pattern

Recall on `surprise` (3.6% of the data, 66 test examples):

| Method | surprise recall |
|---|---|
| Embeddings + logistic regression | 0.20 |
| Embedding centroids | 0.52 |
| Task-specific model | 0.80 |
| Flan-T5 | 0.92 |

Methods fitted on the label distribution learn that predicting a rare class is
usually a losing bet, and hedge. Methods that never saw the distribution have no
such prior. Averaging is also prior-free, which is why the centroid method has
remarkably even per-class recall (0.49–0.57) despite a lower overall score than
logistic regression (0.20–0.81).

`class_weight="balanced"` was tested as the obvious fix. It raised surprise
recall from 0.20 to 0.59, but dropped precision from 0.59 to 0.26 — macro-F1
stayed flat at 0.558 (from 0.564) and accuracy fell from 0.677 to 0.615.
Reweighting moves the decision boundary; it cannot separate classes that overlap
in the representation.

## Label-space mismatch

`j-hartmann/emotion-english-distilroberta-base` emits seven labels — anger,
disgust, fear, joy, neutral, sadness, surprise. The dataset uses six — sadness,
joy, love, anger, fear, surprise. Neither is a subset of the other.

Mapping decisions:

| Model label | Mapped to | Reasoning |
|---|---|---|
| sadness, joy, anger, fear, surprise | themselves | direct match |
| disgust | anger | closest available emotion |
| neutral | joy | no principled equivalent; mapped to the majority class |
| — | love | **unreachable** — the model cannot emit this label |

The `neutral → joy` decision is the weakest link and is essentially arbitrary.
An alternative would be to treat those predictions as abstentions and report
coverage separately, as is done below for the generative method.

This is the practical cost of reusing a task-specific model: strong performance
on shared classes, and a structural blind spot on the ones that differ.

## Generative output parsing

Flan-T5 returns free text, which has to be mapped back to integer labels. With
all six valid emotions listed explicitly in the prompt, **parse coverage was
100%** — every one of the 2,000 replies was a single word from the label set,
so no fallback was needed.

This is worth stating rather than assuming. A parser that silently defaults
unrecognised output to some class would hide a real failure mode inside the F1
score.

Prompt used:

```
Classify the emotion of this tweet as one of: sadness, joy, love, anger, fear, surprise.
Tweet: {text}
Emotion:
```

## Reproducing

```bash
conda env create -f environment.yml
conda activate text-classification-benchmark
jupyter notebook notebooks/01_benchmark.ipynb
```

**Version note:** Flan-T5 is run through the `text2text-generation` pipeline
task, which was removed in later `transformers` releases. The version pinned in
`environment.yml` matters — on a newer release the pipeline call raises
`KeyError: Unknown task text2text-generation`, and the model must be loaded via
`AutoModelForSeq2SeqLM` instead.

## Limitations

- Single seed, single train/test split; no cross-validation or confidence intervals
- `surprise` has only 66 test examples, so per-class differences of a few points are noise
- No latency or cost measurements — the accuracy/expense trade-off is unquantified, and it is the axis that would decide the architecture at production volume
- Flan-T5 results use a single prompt; the model is known to be prompt-sensitive, and no prompt variants were compared
- The encoder is frozen throughout. Fine-tuning it end-to-end is the obvious next step and would likely close the gap with the off-the-shelf model

## What we can do next

1. **Fine-tune** `distilroberta` or similar on the 5,000 training examples. Finding 1 argues the ceiling here is the representation, so this is the highest-value experiment.
2. **Measure latency and cost per document**, turning the results table into an accuracy-vs-expense trade-off.
3. **Test the hybrid** from finding 2 — off-the-shelf model plus a joy/love splitter.
