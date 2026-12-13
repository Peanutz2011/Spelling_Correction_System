import re
from collections import Counter
from flask import Flask, jsonify, render_template, request
from gensim.models import FastText
import nltk
from nltk.corpus import brown
from nltk.tokenize import sent_tokenize, word_tokenize
import csv
from pathlib import Path

app = Flask(__name__)

SAMPLE_CORPUS = """
NA
"""

def load_corpus_sentences() -> list[list[str]]:
    """
    Tokenize corpus into sentences and lowercase word tokens using NLTK
    for FastText training, with fallback to SAMPLE_CORPUS if needed.
    """
    tokenized_sentences = []

    raw_sents = brown.sents()
    for sent_tokens in raw_sents:
        words = [
            w.lower().strip("'")
            for w in sent_tokens if re.fullmatch(r"[A-Za-z']+", w) and w.strip("'")
        ]
        if words:
            tokenized_sentences.append(words)
        else:
            raise ValueError("No valid words found in a sentence from corpus...")

    return tokenized_sentences

def train_fasttext_model(sentences: list[list[str]]) -> FastText:
    """Train a FastText model on tokenized sentences."""
    return FastText(
        sentences=sentences,
        vector_size=50,
        window=3,
        min_count=2,
        min_n=2,
        max_n=4,
        epochs=10,
        seed=42,
    )

# Load and preprocess the corpus
TOKENIZED_SENTENCES = load_corpus_sentences()
# To flatten the tokens into single list from sentences
CORPUS_WORDS = [tok for sent in TOKENIZED_SENTENCES for tok in sent]
# Count the frequency of each unigram in the corpus
UNIGRAM_COUNTS = Counter(CORPUS_WORDS)
# Total number of unigrams in the corpus (for prior probability calculations)
TOTAL_UNIGRAMS = sum(UNIGRAM_COUNTS.values()) or 1
# Get the set of unique vocabulary words from the corpus
VOCAB = set(UNIGRAM_COUNTS.keys())

BIGRAM_COUNTS = Counter()
PREV_WORD_COUNTS = Counter()

for i in range(len(CORPUS_WORDS) - 1):
    w1, w2 = CORPUS_WORDS[i], CORPUS_WORDS[i + 1]
    BIGRAM_COUNTS[(w1, w2)] += 1
    PREV_WORD_COUNTS[w1] += 1

# Train FastText model on the tokenized corpus sentences
TRAINED_FASTTEXT_MODEL = train_fasttext_model(TOKENIZED_SENTENCES)

def min_edit_distance(s1, s2) -> int:
    """Levenshtein minimum edit distance between target word and candidate.
    Reference: https://medium.com/@tsangaebodepython/how-to-implement-edit-distance-in-python-from-scratch-60725850934e
    """
    m, n = len(s1), len(s2)

    # Creating a 2D array with zeros to store distances
    D = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        D[i][0] = i
    for j in range(n + 1):
        D[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1

            insertion = D[i][j - 1] + 1
            deletion = D[i - 1][j] + 1
            substitution = D[i - 1][j - 1] + cost
            
            D[i][j] = min(
                insertion,
                deletion,
                substitution
            )
    return D[m][n]


def bigram_score(prev_word, word, next_word) -> float:
    """Smoothed bigram probability context score."""
    score = 0.0
    v_size = len(VOCAB) or 1

    if prev_word:
        # Get counts for the previous word existing in corpus, defaulting to 0 if not found
        c_prev = PREV_WORD_COUNTS.get(prev_word, 0) 
        # Get counts for the bigram (prev_word, word) existing in corpus, defaulting to 0 if not found
        c_bi = BIGRAM_COUNTS.get((prev_word, word), 0)
        # Calculate the smoothed bigram probability score using add-one (Laplace) smoothing
        score += (c_bi + 1) / (c_prev + 1 * v_size)

    if next_word:
        # Get counts for the current word existing in corpus, defaulting to 0 if not found
        c_cur = PREV_WORD_COUNTS.get(word, 0)
        # Get counts for the bigram (word, next_word) existing in corpus, defaulting to 0 if not found
        c_bi_next = BIGRAM_COUNTS.get((word, next_word), 0)
        # Calculate the smoothed bigram probability score using add-one (Laplace) smoothing
        score += (c_bi_next + 1) / (c_cur + 1 * v_size)

    # Compute frequency of word in the corpus as a prior probability
    c_word = UNIGRAM_COUNTS.get(word, 0)
    score += 0.1 * (c_word / TOTAL_UNIGRAMS)
    return score


def get_candidates(token, prev_word, next_word, max_dist=2, limit=5, top_n_neighbors=40):
    """
    Retrieve subword-similar vocabulary candidates via FastText, filter by edit
    distance, and rank using FastText similarity, edit distance, and bigram context.

    Reference: https://github.com/piskvorky/gensim/blob/develop/gensim/models/fasttext.py
    """
    candidate_pool: dict[str, float] = {}

    # Obtain top 40 similar words using cosine similarity from the FastText model for the given token

    for cand, sim in TRAINED_FASTTEXT_MODEL.wv.most_similar(positive=[token], topn=top_n_neighbors):
        cand_clean = cand.lower().strip("'")

        # If the candidate is in the vocabulary and is not the same as the original token, add it to the candidate pool
        if cand_clean in VOCAB and cand_clean != token:
            if cand_clean not in candidate_pool or sim > candidate_pool[cand_clean]:
                candidate_pool[cand_clean] = float(sim)


    # 2. Fallback scan over VOCAB if FastText returns too few edit-filtered matches
    # candidates = []
    # seen = set()

    # def build_entry(cand: str, sim: float, dist: int):
    #     ctx = bigram_score(prev_word, cand, next_word)
    #     freq_prior = UNIGRAM_COUNTS[cand] / TOTAL_UNIGRAMS
    #     # Combine FastText similarity, bigram context, and frequency while penalizing edits
    #     combined_score = (sim * 0.45) + (ctx * 0.45) + (freq_prior * 0.10) - (0.20 * dist)
    #     return {
    #         "word": cand,
    #         "edit_distance": dist,
    #         "similarity": round(sim, 4),
    #         "context_score": round(ctx, 5),
    #         "frequency": UNIGRAM_COUNTS[cand],
    #         "_rank": (-round(combined_score, 6), dist, -ctx, -UNIGRAM_COUNTS[cand]),
    #     }

    for cand, sim in candidate_pool.items():
        if abs(len(cand) - len(token)) > max_dist:
            continue
        dist = min_edit_distance(token, cand)
        if 1 <= dist <= max_dist:
            candidates.append(build_entry(cand, sim, dist))
            seen.add(cand)

    if len(candidates) < limit:
        t_len = len(token)
        for cand in VOCAB:
            if cand in seen or abs(len(cand) - t_len) > max_dist:
                continue
            dist = min_edit_distance(token, cand)
            if 1 <= dist <= max_dist:
                sim = 0.0
                if cand in TRAINED_FASTTEXT_MODEL.wv:
                    try:
                        sim = float(TRAINED_FASTTEXT_MODEL.wv.similarity(token, cand))
                    except Exception:
                        sim = 0.0
                candidates.append(build_entry(cand, sim, dist))
                seen.add(cand)

    candidates.sort(key=lambda x: x["_rank"])
    top = candidates[:limit]
    for item in top:
        del item["_rank"]
    return top


def analyze_text(text: str):
    """Detect non-word & real-word errors."""

    token_matches = list(re.finditer(r"[A-Za-z']+|[^A-Za-z']+", text))
    word_entries = []

    for _, m in enumerate(token_matches):
        raw = m.group(0)
        if re.fullmatch(r"[A-Za-z']+", raw):
            word_entries.append({
                "raw": raw,
                "clean": raw.lower().strip("'"),
                "start": m.start(),
                "end": m.end(),
            })

    errors = []

    for i, w in enumerate(word_entries):
        clean = w["clean"]
        if not clean or len(clean) == 1 and clean not in {"a", "i"}:
            continue

        prev_w = word_entries[i - 1]["clean"] if i > 0 else None
        next_w = word_entries[i + 1]["clean"] if i + 1 < len(word_entries) else None

        # For non-word errors, check if the cleaned token is in the vocabulary
        if clean not in VOCAB:
            suggestions = get_candidates(clean, prev_w, next_w, max_dist=2, limit=5)
            errors.append({
                "word": w["raw"],
                "start": w["start"],
                "end": w["end"],
                "type": "non-word",
                "reason": "Word not found in corpus vocabulary.",
                "suggestions": suggestions,
            })
        else:
            # For real-word errors, check if the bigram context is unusual
            if prev_w or next_w:
                current_ctx = bigram_score(prev_w, clean, next_w)
                neighbors = get_candidates(clean, prev_w, next_w, max_dist=1, limit=5)
                better_alts = [
                    c for c in neighbors
                    if c["context_score"] > current_ctx * 3 and c["context_score"] > 0.002
                ]
                # Check for weak context (low bigram probability) and suggest alternatives if available
                if current_ctx < 0.001 and better_alts:
                    errors.append({
                        "word": w["raw"],
                        "start": w["start"],
                        "end": w["end"],
                        "type": "real-word",
                        "reason": "Valid word, but unusual in this bigram context.",
                        "suggestions": better_alts[:3],
                    })

    return errors


def export_unigram_priors_to_csv(
    unigram_counts: dict[str, int],
    total_unigrams: int,
    output_path: str = "unigram_priors.csv"
    ) -> Path:

    """Export unigram counts and prior probabilities to a CSV file."""
    path = Path(output_path)
    total = total_unigrams or 1

    items = unigram_counts.items()
    items = sorted(items, key=lambda kv: (-kv[1], kv[0]))

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "count", "prior"])
        for word, count in items:
            prior = count / total
            writer.writerow([word, count, f"{prior:.8f}"])

    return path

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/check", methods=["POST"])
def api_check():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if len(text) > 500:
        return jsonify({"error": "Text exceeds the 500-character limit."}), 400

    errors = analyze_text(text)
    return jsonify({"errors": errors})


@app.route("/api/corpus", methods=["GET"])
def api_corpus():
    query = (request.args.get("q") or "").strip().lower()
    order = request.args.get("order").strip().lower()
    words = sorted(VOCAB, reverse=(order == "desc"))
    
    if query:
        words = [w for w in words if query in w]

    if order == "freq_desc":
        words.sort(key=lambda w: (-UNIGRAM_COUNTS[w], w))
    elif order == "asc":
        words.sort(key=lambda w: w)
    else:
        words.sort(key=lambda w: w, reverse=True)

    items = [{"word": w, "count": UNIGRAM_COUNTS[w]} for w in words]
    return jsonify({
        "total_unique": len(VOCAB),
        "filtered_count": len(items),
        "words": items,
    })


if __name__ == "__main__":
    app.run(debug=True)


    # csv_file = export_unigram_priors_to_csv(
    #     UNIGRAM_COUNTS,
    #     TOTAL_UNIGRAMS,
    #     output_path="unigram_priors.csv"
    # )

    # test_sentences = [
    #         # Non-word typos (edit distance 1 and 2, plus FastText subword matching)
    #         "Teh quik brwon fox jmps ovr the lzay dog.",
    #         "The speling corection algorthm checks candidate wrds.",
    #         "We neeed to test how the systm handles mistaks.",
    #         # Real-word context test ("form" vs. "from" in a common bigram context)
    #         "They traveled form the city to the coast.",
    #         # Clean sentence (should ideally produce 0 or very few flags)
    #         "The president spoke about the new policy in Washington.",
    #     ]

    # for sent in test_sentences:
    #     print("-" * 65)
    #     print("Input :", sent)
    #     results = analyze_text(sent)
    #     if not results:
    #         print("  No errors detected.")
    #         continue

    #     for err in results:
    #         span_text = sent[err["start"] : err["end"]]
    #         top_3 = [
    #             f"{s['word']} (d={s['edit_distance']}, sim={s['similarity']}, ctx={s['context_score']})"
    #             for s in err["suggestions"][:3]
    #         ]
    #         print(
    #             f"  [{err['type']}] '{err['word']}' at [{err['start']}:{err['end']}] "
    #             f"(slice='{span_text}') -> {', '.join(top_3) or 'no candidates'}"
    #         )