# Medical Spelling Error Detection and Correction

A probabilistic spelling checker for medical text, built with NLTK and a biomedical transformer.

> **Status:** design stage. This README describes the planned system.

## Features

- Detects **non-word errors** (the word does not exist)
- Detects **real-word errors** (the word exists but is wrong in context)
- Highlights errors; click a word to see suggestions with their minimum edit distance
- Shows a sorted list of all corpus words, with search

## Corpus

[PubMed 20k RCT](https://github.com/Franck-Dernoncourt/pubmed-rct): sentences from abstracts of medical randomised controlled trials.

Use the `PubMed_20k_RCT` folder, **not** `PubMed_20k_RCT_numbers_replaced_with_at_sign`.

| File | Use |
|---|---|
| `train.txt` | Build the vocabulary and bigram counts |
| `dev.txt` | Tune smoothing and the real-word threshold |
| `test.txt` | Final evaluation only |

**Preprocessing:** remove blank lines, `###` abstract ID lines and section labels (such as `BACKGROUND` or `METHODS`).

## Techniques

| Technique | Purpose |
|---|---|
| Vocabulary lookup | Detect non-word errors |
| Damerau-Levenshtein distance | Generate candidate words |
| Bigram model with smoothing | Score words in context |
| Noisy channel model | Rank candidates |
| Biomedical masked language model (e.g. BiomedBERT) | Re-check suspected real-word errors |

## How it works

1. Tokenise the input text.
2. **Non-words:** if a word is not in the vocabulary, generate candidates within edit distance 2 and rank them.
3. **Real-words:** compare each word with similar candidates using the bigram model. The transformer checks any word flagged.
4. Highlight errors and show the top 5 suggestions.

## Requirements

- Python 3
- `nltk`, `transformers`, `torch`
- Tkinter (included with most Python installations)

```bash
pip install nltk transformers torch
```

## Evaluation

Insert known errors into held-out text. Report non-word and real-word results separately, for the bigram model alone and with the transformer:

- Detection precision and recall
- Top-1 correction accuracy
- Top-5 correction accuracy

## Limitations

- Correct words missing from the corpus may be flagged as errors.
- A bigram model only considers neighbouring words.
- A PubMed-trained transformer may already have seen some test abstracts.
- The system is designed for medical English, not general text.

## Reference

Dernoncourt, F., & Lee, J. Y. (2017). PubMed 200k RCT: A dataset for sequential sentence classification in medical abstracts. In *Proceedings of the Eighth International Joint Conference on Natural Language Processing (Volume 2: Short Papers)* (pp. 308–313). Asian Federation of Natural Language Processing. https://aclanthology.org/I17-2052/
