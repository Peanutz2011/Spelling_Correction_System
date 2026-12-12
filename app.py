import re
from collections import Counter
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Fallback corpus in case NLTK data isn't downloaded yet
SAMPLE_CORPUS = """
NA
"""


def load_corpus_text():
    """Load corpus text from NLTK if available, otherwise use fallback text."""
    try:
        import nltk
        from nltk.corpus import brown

        try:
            words = [w.lower() for w in brown.words() if re.fullmatch(r"[a-z]+", w.lower())]
            if words:
                return words
        except LookupError:
            # Attempt quiet download once; fall back gracefully if offline
            try:
                nltk.download("brown", quiet=True)
                words = [w.lower() for w in brown.words() if re.fullmatch(r"[a-z]+", w.lower())]
                if words:
                    return words
            except Exception:
                pass
    except ImportError:
        pass

    return re.findall(r"[a-z]+", SAMPLE_CORPUS.lower())


CORPUS_WORDS = load_corpus_text()
UNIGRAM_COUNTS = Counter(CORPUS_WORDS)
VOCAB = set(UNIGRAM_COUNTS.keys())
TOTAL_UNIGRAMS = sum(UNIGRAM_COUNTS.values()) or 1

BIGRAM_COUNTS = Counter()
PREV_WORD_COUNTS = Counter()

for i in range(len(CORPUS_WORDS) - 1):
    w1, w2 = CORPUS_WORDS[i], CORPUS_WORDS[i + 1]
    BIGRAM_COUNTS[(w1, w2)] += 1
    PREV_WORD_COUNTS[w1] += 1


def min_edit_distance(s1: str, s2: str) -> int:
    """Standard Levenshtein minimum edit distance (insert, delete, substitute = cost 1)."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )
    return dp[m][n]


def bigram_score(prev_word: str | None, word: str, next_word: str | None) -> float:
    """Smoothed bigram probability context score."""
    score = 0.0
    v_size = len(VOCAB) or 1

    if prev_word:
        c_prev = PREV_WORD_COUNTS.get(prev_word, 0)
        c_bi = BIGRAM_COUNTS.get((prev_word, word), 0)
        score += (c_bi + 0.1) / (c_prev + 0.1 * v_size)

    if next_word:
        c_cur = PREV_WORD_COUNTS.get(word, 0)
        c_bi_next = BIGRAM_COUNTS.get((word, next_word), 0)
        score += (c_bi_next + 0.1) / (c_cur + 0.1 * v_size)

    # Slight unigram prior tie-breaker
    score += 0.01 * (UNIGRAM_COUNTS.get(word, 0) / TOTAL_UNIGRAMS)
    return score


def get_candidates(token: str, prev_word: str | None, next_word: str | None, max_dist: int = 2, limit: int = 5):
    """Find candidate words within max_dist edit distance, ranked for context & closeness."""
    candidates = []
    t_len = len(token)

    for cand in VOCAB:
        if abs(len(cand) - t_len) > max_dist:
            continue
        dist = min_edit_distance(token, cand)
        if 1 <= dist <= max_dist:
            ctx = bigram_score(prev_word, cand, next_word)
            # Lower edit distance is better; higher context score is better
            rank_key = (dist, -ctx, -UNIGRAM_COUNTS[cand])
            candidates.append({
                "word": cand,
                "edit_distance": dist,
                "context_score": round(ctx, 5),
                "frequency": UNIGRAM_COUNTS[cand],
                "_rank": rank_key,
            })

    candidates.sort(key=lambda x: x["_rank"])
    top = candidates[:limit]
    for item in top:
        del item["_rank"]
    return top


def analyze_text(text: str):
    """Tokenize text preserving character spans and detect non-word & real-word errors."""
    # Match word tokens and non-word spans so we know exact start/end offsets
    token_matches = list(re.finditer(r"[A-Za-z']+|[^A-Za-z']+", text))
    word_entries = []

    for idx, m in enumerate(token_matches):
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

        # Case 1: Non-word error (not in vocabulary)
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
            # Case 2: Real-word error check using bigram context
            if prev_w or next_w:
                current_ctx = bigram_score(prev_w, clean, next_w)
                neighbors = get_candidates(clean, prev_w, next_w, max_dist=1, limit=5)
                better_alts = [
                    c for c in neighbors
                    if c["context_score"] > current_ctx * 3 and c["context_score"] > 0.002
                ]
                # Flag if current bigram context is very weak and strong alternatives exist
                if current_ctx < 0.0015 and better_alts:
                    errors.append({
                        "word": w["raw"],
                        "start": w["start"],
                        "end": w["end"],
                        "type": "real-word",
                        "reason": "Valid word, but unusual in this bigram context.",
                        "suggestions": better_alts[:5],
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

    errors = analyze_text(text)
    return jsonify({"errors": errors})


@app.route("/api/corpus", methods=["GET"])
def api_corpus():
    query = (request.args.get("q") or "").strip().lower()
    order = request.args.get("order", "asc")

    words = sorted(VOCAB, reverse=(order == "desc"))
    if query:
        words = [w for w in words if query in w]

    items = [{"word": w, "count": UNIGRAM_COUNTS[w]} for w in words]
    return jsonify({
        "total_unique": len(VOCAB),
        "filtered_count": len(items),
        "words": items,
    })


if __name__ == "__main__":
    app.run(debug=True)