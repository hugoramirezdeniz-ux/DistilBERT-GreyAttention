# DistilBERT-GreyAttention

**How much attention do political parties give to older people in their electoral manifestos?** DistilBERT-GreyAttention helps answer this question by identifying English-language quasi-sentences that address older people or policies directly relevant to them.

[Download the trained model (RAR, 248 MB)](https://github.com/hugoramirezdeniz-ux/DistilBERT-GreyAttention/releases/download/v1.0.0/model.rar) · [Release notes](https://github.com/hugoramirezdeniz-ux/DistilBERT-GreyAttention/releases/tag/v1.0.0)

## What the classifier measures

The model builds on [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased).

Each input is a *quasi-sentence*, a unit of text expressing one political idea. The topic covers pensions and retirement as well as ageing, care for older people and other age-specific issues. A general pledge to improve healthcare, for example, differs from a pledge to expand home care for older adults.

Both support for and opposition to a pension reform count as attention to the topic. The label alone tells us nothing about the direction of the proposed policy.

## Quick start

1. Download and extract the [repository source code](https://github.com/hugoramirezdeniz-ux/DistilBERT-GreyAttention/archive/refs/heads/main.zip), or clone the repository.
2. Download [model.rar](https://github.com/hugoramirezdeniz-ux/DistilBERT-GreyAttention/releases/download/v1.0.0/model.rar) separately. Extract it with a RAR-compatible tool into the directory containing `classifier.py`. Check that the weights are at `model/model.safetensors` alongside `config.json`, `tokenizer.json` and `tokenizer_config.json`.
3. Open a terminal in that directory and install the dependencies, preferably in a fresh Python environment.

```bash
python -m pip install -r requirements.txt
```

Run the following example from the same directory. The first call loads the model from disk. Subsequent calls reuse it.

```python
from classifier import classify

result = classify("We will raise the minimum pension.")
print(result["label"], result["probability"])
```

| Output | Meaning |
| --- | --- |
| `probability` | Model score for the positive class, even when the predicted label is 0 |
| `label` | 1 if the score is at least 0.80, otherwise 0 |

The threshold was selected on the validation set. Choosing the most likely class by default can change the results.

## From quasi-sentences to manifesto salience

Pass the complete list of English quasi-sentences from **one manifesto** to `classify_many`. The function preserves their order. The following short example illustrates the calculation.

```python
from classifier import classify_many

texts = [
    "We will expand home care for older people.",
    "We will invest in railway infrastructure.",
    "We will protect the purchasing power of pensioners.",
]

results = classify_many(texts)
for text, result in zip(texts, results):
    print(result["label"], text)

positive_count = sum(result["label"] for result in results)
grey_attention = 100 * positive_count / len(results)
print(f"Grey Attention: {grey_attention:.2f}%")
```

Grey Attention is the percentage of all quasi-sentences in a manifesto classified as positive. Use the binary labels for this calculation. Averaging the probabilities would yield a different measure.

## Test performance

The original thesis evaluation used **1,474 held-out quasi-sentences**, of which 54 (3.66%) were annotated as positive. The model identified 49 of those 54 and made 7 false positive predictions.

| Metric | Result |
| --- | ---: |
| Precision | 87.50% |
| Recall | 90.74% |
| F1 score | 89.09% |
| False positive rate | 0.49% |
| Accuracy | 99.19% |

Positive examples are rare, so small numbers of false positives can affect estimated salience. The predicted share in the test set was 3.80% (56 of 1,474). Similar aggregate shares can mask errors on individual quasi-sentences.

## Scope and limitations

- Supply pre-segmented English text. The script does not translate or split manifestos.
- Inputs are truncated to 96 tokens, including special tokens. The script runs on CPU in batches of up to 64.
- The evaluation covers electoral manifesto text. Validate performance on a labelled sample before applying the model to a different domain.
- This release provides inference code, weights and tokenizer files. Training notebooks and annotated datasets are excluded.

This classifier was developed as part of an undergraduate thesis and has not undergone independent external validation or peer review. Reported performance metrics are based exclusively on the original evaluation dataset. Results should therefore be interpreted with caution, particularly when applied to different corpora, political contexts or time periods.

## Suggested citation
Ramírez Déniz, H. (2026). *DistilBERT-GreyAttention* (v1.0.0) [Model and inference code]. GitHub. https://github.com/hugoramirezdeniz-ux/DistilBERT-GreyAttention/releases/tag/v1.0.0

## License

Copyright © 2026 Hugo Ramírez Déniz.

The inference code and fine-tuned model weights distributed with [v1.0.0](https://github.com/hugoramirezdeniz-ux/DistilBERT-GreyAttention/releases/tag/v1.0.0) are licensed under the [Apache License 2.0](LICENSE).

Hugo Ramírez Déniz fine-tuned [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased) for binary classification of electoral manifesto quasi-sentences. The original model and tokenizer are available under Apache 2.0. Please include a copy of the license when redistributing the model.
