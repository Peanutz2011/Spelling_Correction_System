from collections import Counter
from nltk.tokenize import word_tokenize
import csv
from pathlib import Path
from transformers import BertTokenizer, BertForMaskedLM
import torch

PUBMED_TRAIN_PATH = Path("PubMed_20k_RCT/train.txt")

def load_corpus_sentences(filepath: Path) -> list[list[str]]:
    """
    Tokenize corpus into sentences and lowercase word tokens using NLTK
    """
    tokenized_sentences = []
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as f:
        for line in f:

            """
            Preprocessing: lowercase, strip punctuation, and tokenize into words.
            """
            # Ignore ID labelling in dataset
            if not line or line.startswith("###"):
                continue

            # Split label & sentence text
            splitparts = line.split("\t", maxsplit=1)
            sentence = splitparts[1] if len(splitparts) > 1 else splitparts[0]

            # Using NLTK tokenizer
            tokens = word_tokenize(sentence)

            words = [
                w.strip("'").lower()
                for w in tokens if w.strip("'")
            ]

            if words:
                tokenized_sentences.append(words)

    return tokenized_sentences


TOKENIZED_SENTENCES = []
CORPUS_WORDS = []
UNIGRAM_COUNTS = Counter()
TOTAL_UNIGRAMS = 1
VOCAB = set()
BIGRAM_COUNTS = Counter()
PREV_WORD_COUNTS = Counter()
MAX_BIGRAM_SCORE = 1.0

BERT_MODEL_NAME = "bert-base-uncased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {DEVICE}\n")
# Load pretrained BERT Masked LM for contextual candidate scoring
BERT_TOKENIZER = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
BERT_MODEL = BertForMaskedLM.from_pretrained(BERT_MODEL_NAME).to(DEVICE)
BERT_MODEL.eval()


def init_corpus_resources(filepath: Path = PUBMED_TRAIN_PATH) -> None:
    global TOKENIZED_SENTENCES, CORPUS_WORDS, UNIGRAM_COUNTS, TOTAL_UNIGRAMS
    global VOCAB, BIGRAM_COUNTS, PREV_WORD_COUNTS

    # Load and preprocess the corpus
    TOKENIZED_SENTENCES = load_corpus_sentences(filepath)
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

    # Cache a practical reference scale so bigram scores sit near [0, 1] when blended
    v_size = len(VOCAB) or 1
    top_bi = max(BIGRAM_COUNTS.values(), default=0)
    top_prev = max((PREV_WORD_COUNTS[w1] for (w1, _), c in BIGRAM_COUNTS.items() if c == top_bi), default=1)
    MAX_BIGRAM_SCORE = max((top_bi + 1) / (top_prev + v_size), 1e-6)


def DL_min_edit_distance(s1, s2) -> int:
    """Damerau-Levenshtein (OSA) edit distance between target word and candidate.
    Resource: https://github.com/TheAlgorithms/Python/blob/master/strings/damerau_levenshtein_distance.py"""
    
    m, n = len(s1), len(s2)
    # Create a dynamic programming matrix to store the distances
    dp_matrix = [[0] * (n + 1) for _ in range(m + 1)]

    # Initialize the matrix
    for i in range(m + 1):
        dp_matrix[i][0] = i
    for j in range(n + 1):
        dp_matrix[0][j] = j

    # Fill the matrix
    for i, first_char in enumerate(s1, start=1):
        for j, second_char in enumerate(s2, start=1):
            cost = int(first_char != second_char)

            dp_matrix[i][j] = min(
                dp_matrix[i - 1][j] + 1,  # Deletion
                dp_matrix[i][j - 1] + 1,  # Insertion
                dp_matrix[i - 1][j - 1] + cost,  # Substitution
            )

            if (
                i > 1
                and j > 1
                and s1[i - 1] == s2[j - 2]
                and s1[i - 2] == s2[j - 1]
            ):
                # Transposition
                dp_matrix[i][j] = min(dp_matrix[i][j], dp_matrix[i - 2][j - 2] + cost)

    return dp_matrix[m][n]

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

def score_single_word_context(
    word: str,
    prev_word: str | None,
    next_word: str | None,
) -> float:
    """Return BERT masked-token context score for a single word."""
    bert_ctx = bert_context_scores([word], prev_word, next_word).get(word, 0.0)
    bi_norm = min(bigram_score(prev_word, word, next_word) / MAX_BIGRAM_SCORE, 1.0)
    return bert_ctx, bi_norm

def get_candidates(token, prev_word, next_word, max_dist=2, limit=5, max_pool: int = 80):
    """
    Generate candidate corrections for a given token based on edit distance,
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
        bi_raw = bigram_score(prev_word, cand, next_word)
        bi_norm = min(bi_raw / MAX_BIGRAM_SCORE, 1.0)
        freq_prior = UNIGRAM_COUNTS[cand] / TOTAL_UNIGRAMS

        bigram_weight = 0.5
        # Weight BERT context strongly, with unigram prior and edit-distance penalty
        combined_score = (ctx * 2.5) + (freq_prior * 0.15) + (bi_norm * bigram_weight) - (0.25 * dist)
        ranked_candidates.append({
            "word": cand,
            "edit_distance": dist,
            "similarity": round(ctx, 4),
            "context_score": round(ctx, 5),
            "bigram_score": round(bi_norm, 5),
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
    nltk_tokens = word_tokenize(text)
    word_entries = []
    cursor = 0
    for raw in nltk_tokens:
        if not raw.strip("'"):
            continue
        cleaned = raw.lower().strip("'")
        if not cleaned:
            continue

        start = text.find(raw, cursor)
        if start == -1:
            start = text.lower().find(raw.lower(), cursor)
        if start == -1:
            start = cursor
        end = start + len(raw)
        cursor = end

        word_entries.append({
            "raw": raw,
            "clean": cleaned,
            "start": start,
            "end": end,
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
                current_ctx, current_bi = score_single_word_context(clean, prev_w, next_w)
                neighbors = get_candidates(clean, prev_w, next_w, max_dist=1, limit=5)
                better_alts = [
                    c for c in neighbors
                    if c["context_score"] > current_ctx * 3 
                    and (c["context_score"] > 0.002 or c["bigram_score"] > current_bi * 2)
                ]
                # Check for weak context (low bigram probability) and suggest alternatives if available
                if (current_ctx < 0.001 or current_bi < 0.02) and better_alts:
                    errors.append({
                        "word": w["raw"],
                        "start": w["start"],
                        "end": w["end"],
                        "type": "real-word",
                        "reason": "Valid word, but unusual in this BERT context.",
                        "suggestions": better_alts[:3],
                    })

    return errors


if __name__ == "__main__":
    init_corpus_resources(PUBMED_TRAIN_PATH)

    sample_texts = [
        # Non-word errors ("treatmnet" -> treatment, "patinets" -> patients)
        "Patients in the treatmnet group showed higher recovery rates than patinets on placebo.",
        # Real-word error ("trail" -> trial, "dose" -> done/does)
        "This randomized clinical trail evaluated the daily dose of the study drug.",
    ]

    for idx, sample in enumerate(sample_texts, start=1):
        print(f"\n--- Sample {idx} ---")
        print("Text:", sample)
        detected = analyze_text(sample)
        for err in detected:
            print(
                f"  [{err['type']}] '{err['word']}' ({err['start']}:{err['end']}) -> "
                f"{[s['word'] for s in err['suggestions']]}"
            )

    # Direct check on get_candidates for a single token in context
    # print("\nDirect candidates for 'treatmnet':")
    # print(get_candidates("treatmnet", prev_word="the", next_word="group", max_dist=2, limit=5))