Corpus: NUCLE 3.2 (CoNLL-2014 preprocessed)

NUS Corpus of Learner English, as released for the CoNLL-2014 shared task: real student essays with human-annotated errors and corrections.

| Item | Value |
|---|---|
| Sentences | 57,151 |
| Words in the original sentences | 1,161,567 |
| Words after applying the corrections (the clean corpus) | 1,144,851 |
| Distinct words in the clean corpus (alphabetic, lower-cased) | 19,647 |
| Annotated edits | 44,482 |
| Spelling and mechanics edits (`Mec`) | 3,028 |
| Single-word spelling errors usable as test cases | 308 |


---

## 1. Flow

```
nucle_m2_raw.csv  (the only data file the GUI reads)
        |
        v
[1] Load: S rows = student sentences (with errors), A rows = annotated edits
        |
        v
[2] Build clean corpus: apply each sentence's A-row corrections
        |
        v
[3] Corpus statistics: vocabulary + word counts + bigram counts
        |
        v
User picks a sentence from the CSV, or types / pastes text
        |
        v
[4] Tokenise (NLTK)
        |
        +--> [5] Non-word check: word not in vocabulary?
        |         |
        |         v
        |    [6] Candidates: vocabulary words within 1-2 edits (edit distance)
        |         |
        |         v
        |    [7] Rank: bigram probability with previous and next word,
        |         adjusted by edit distance -> top suggestions
        |
        +--> [8] Real-word check (words that passed step 5):
                  mask the word, ask BERT; if BERT strongly prefers a
                  similar word (edit distance 1-2) over the written one, flag it
                  |
                  v
             Suggestions = the preferred similar words, with edit distance
        |
        v
[9] GUI: highlight errors, click a word -> suggestions + edit distance,
         click a suggestion -> replace it, side panel with sorted searchable word list
```


---

## 2. How to use

1. Put `nucle_m2_raw.csv` in the same folder as the application.
2. Run the app: `GUI.py`. On the first run it builds the clean corpus, vocabulary and bigram counts from the CSV (these can be cached for faster start-ups).
3. Choose a sentence from the CSV list, or paste your own text, and click **Check**.
4. Non-word and real-word errors are highlighted in different colours. Click a highlighted word to see suggestions with their minimum edit distance; click a suggestion to apply it.
5. Use the side panel to browse or search every word in the corpus.

### Loading the CSV

```python
import pandas as pd
df = pd.read_csv("nucle_m2_raw.csv", keep_default_na=False)
sentences = df[df.line_type == "S"]      # text to check (contains the errors)
edits     = df[df.line_type == "A"]      # answer key: error_type and correction
```

### Checking the system against the answer key

For each of the 308 test cases, check whether the wrong word is flagged and whether the correct word is in the top 1 and top 5 suggestions. Report non-word and real-word results separately.

---

## 3. References (APA 7)

Daniel Dahlmeier, Hwee Tou Ng, and Siew Mei Wu (2013). Building a Large Annotated Corpus of Learner English: The NUS Corpus of Learner English. Proceedings of the Eighth Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2013), pp. 22–31. Atlanta, Georgia, USA.

