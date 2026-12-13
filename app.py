import re
from collections import Counter
from flask import Flask, jsonify, render_template, request
from gensim.models import FastText
from nltk.corpus import brown
from nltk.tokenize import sent_tokenize, word_tokenize
import csv
from pathlib import Path
from transformers import BertTokenizer, BertForMaskedLM
import torch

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
        # else:
        #     raise ValueError("No valid words found in a sentence from corpus...")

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

BERT_MODEL_NAME = "bert-base-uncased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load pretrained BERT Masked LM for contextual candidate scoring
BERT_TOKENIZER = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
BERT_MODEL = BertForMaskedLM.from_pretrained(BERT_MODEL_NAME).to(DEVICE)
BERT_MODEL.eval()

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


def DL_min_edit_distance(s1, s2) -> int:
    """Damerau-Levenshtein (OSA) edit distance between target word and candidate."""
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
                substitution,
            )

            # Adjacent transposition: e.g., "ro" <-> "or"
            if (
                i > 1
                and j > 1
                and s1[i - 1] == s2[j - 2]
                and s1[i - 2] == s2[j - 1]
            ):
                transposition = D[i - 2][j - 2] + cost
                if transposition < D[i][j]:
                    D[i][j] = transposition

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
    # c_word = UNIGRAM_COUNTS.get(word, 0)
    # score += 0.1 * (c_word / TOTAL_UNIGRAMS)
    return score

def bert_context_scores(
    candidates: list[str],
    prev_word: str | None,
    next_word: str | None,
) -> dict[str, float]:
    """
    Score candidate words using BERT's masked-token probabilities for
    `[prev_word] [MASK] [next_word]`.
    """
    if not candidates or (not prev_word and not next_word):
        return {c: 0.0 for c in candidates}

    prefix = prev_word if prev_word else ""
    suffix = next_word if next_word else ""
    masked_text = f"{prefix} {BERT_TOKENIZER.mask_token} {suffix}".strip()

    inputs = BERT_TOKENIZER(masked_text, return_tensors="pt").to(DEVICE)
    mask_token_index = torch.where(
        inputs["input_ids"][0] == BERT_TOKENIZER.mask_token_id
    )[0]

    if len(mask_token_index) == 0:
        return {c: 0.0 for c in candidates}

    mask_idx = mask_token_index[0].item()

    with torch.no_grad():
        outputs = BERT_MODEL(**inputs)
        logits = outputs.logits[0, mask_idx]
        probs = torch.softmax(logits, dim=-1)

    scores: dict[str, float] = {}
    for cand in candidates:
        sub_ids = BERT_TOKENIZER.encode(cand, add_special_tokens=False)
        if not sub_ids:
            scores[cand] = 0.0
            continue
        # Use average probability across subword pieces if BERT splits the word
        cand_prob = sum(float(probs[tid].item()) for tid in sub_ids) / len(sub_ids)
        scores[cand] = cand_prob

    return scores

def get_candidates(token, prev_word, next_word, max_dist=2, limit=5, max_pool: int = 80):
    """
    Retrieve subword-similar vocabulary candidates via FastText, filter by edit
    distance, and rank using FastText similarity, edit distance, and bigram context.

    Reference: https://github.com/piskvorky/gensim/blob/develop/gensim/models/fasttext.py
    """
    t_len = len(token)
    raw_matches: list[tuple[str, int]] = []

    # Collect VOCAB words within edit distance (<= max_dist)
    for cand in VOCAB:
        if cand == token or abs(len(cand) - t_len) > max_dist:
            continue
        dist = DL_min_edit_distance(token, cand)
        if 1 <= dist <= max_dist:
            raw_matches.append((cand, dist))

    if not raw_matches:
        return []

    # Sort preliminarily by edit distance & frequency so we cap BERT calls on huge pools
    raw_matches.sort(key=lambda pair: (pair[1], -UNIGRAM_COUNTS[pair[0]], pair[0]))
    pool = raw_matches[:max_pool]

    cand_words = [c for c, _ in pool]
    bert_scores = bert_context_scores(cand_words, prev_word, next_word)

    ranked_candidates = []
    for cand, dist in pool:
        ctx = bert_scores.get(cand, 0.0)
        freq_prior = UNIGRAM_COUNTS[cand] / TOTAL_UNIGRAMS
        # Weight BERT context strongly, with unigram prior and edit-distance penalty
        combined_score = (ctx * 2.5) + (freq_prior * 0.15) - (0.25 * dist)
        ranked_candidates.append({
            "word": cand,
            "edit_distance": dist,
            "similarity": round(ctx, 4),
            "context_score": round(ctx, 5),
            "frequency": UNIGRAM_COUNTS[cand],
            "_rank": (dist, -round(combined_score, 4), -ctx, -UNIGRAM_COUNTS[cand]),
        })

    ranked_candidates.sort(key=lambda x: x["_rank"])
    top = ranked_candidates[:limit]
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

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/check", methods=["POST"])
def api_check():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if len(text) > 500:
        return jsonify({"error": "Text exceeds the 500-character limit."}), 400
    
    neighbors = TRAINED_FASTTEXT_MODEL.wv.most_similar(positive=["mroning"], topn=200)
    ranks = [
        (idx + 1, w, round(s, 4))
        for idx, (w, s) in enumerate(neighbors)
        if w.lower().strip("'") == "morning"
    ]
    
    app.logger.info("morning in VOCAB=%s | ranks=%s", "morning" in VOCAB, ranks)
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
    