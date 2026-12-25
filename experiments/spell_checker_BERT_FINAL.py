from collections import Counter
from nltk.tokenize import word_tokenize
from pathlib import Path
from transformers import BertTokenizer, BertForMaskedLM
import torch
import re

PUBMED_TRAIN_PATH = Path("PubMed_20k_RCT/train.txt")
HTTP_URL_RE = re.compile(r"\bhttps?://\S+", re.IGNORECASE)

_WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)*$") # For trimming leading/trailing apostrophes in tokens
TOKENIZED_SENTENCES = []
CORPUS_WORDS = []
UNIGRAM_COUNTS = Counter()
TOTAL_UNIGRAMS = 1
VOCAB = set()
BIGRAM_COUNTS = Counter()
PREV_WORD_COUNTS = Counter()
MAX_BIGRAM_SCORE = 1.0

BERT_MODEL_NAME = "bert-base-uncased"

# Load pretrained BERT Masked LM for contextual candidate scoring
BERT_TOKENIZER = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
BERT_MODEL = BertForMaskedLM.from_pretrained(BERT_MODEL_NAME)
BERT_MODEL.eval()


def tokenization(filepath: Path) -> list[list[str]]:
    """
    Tokenize corpus into sentences and lowercase word tokens using NLTK
    """
    tokenized_sentences_NLTK = []
    
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as f:
        print(f"Corpus size: {path.stat().st_size / 1024:.2f} KB")
        for line in f:

            # Ignore ID labelling in dataset
            if not line or line.startswith("###"):
                continue

            # Split label & sentence text
            splitparts = line.split("\t", maxsplit=1)
            sentence = splitparts[1] if len(splitparts) > 1 else splitparts[0]
            masked = HTTP_URL_RE.sub("URLTOKEN", sentence)

            # Strip leading/trailing apostrophes and lowercase tokens
            normalized = []
            for raw in word_tokenize(masked):
                cleaned = raw.lower().strip("'")
                if not cleaned:
                    continue
                normalized.append(cleaned)

            if normalized:
                tokenized_sentences_NLTK.append(normalized)
    
    return tokenized_sentences_NLTK


def initialization(filepath: Path = PUBMED_TRAIN_PATH) -> None:
    
    global UNIGRAM_COUNTS, TOTAL_UNIGRAMS, VOCAB
    global BIGRAM_COUNTS, PREV_WORD_COUNTS, MAX_BIGRAM_SCORE

    # Load and preprocess the corpus
    TOKENIZED_SENTENCES = tokenization(filepath)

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

    # Calculate the maximum bigram score for normalization purposes
    v_size = len(VOCAB)
    top_bi = max(BIGRAM_COUNTS.values(), default=0)
    top_prev = max((PREV_WORD_COUNTS[w1] for (w1, _), c in BIGRAM_COUNTS.items() if c == top_bi), default=1)
    MAX_BIGRAM_SCORE = max((top_bi + 1) / (top_prev + v_size), 1e-6) # Laplace smoothing, 1e-6 to prevent division by zero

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

def bert_context_scores(candidates: list[str],prev_word: str | None, next_word: str | None):
    """
    For a list of candidate words, compute BERT masked-token context scores based on the previous and next words in the context. 
    Returns a dictionary mapping each candidate to its BERT context score.
    """

    # Handling edge cases where there are no candidates or no context words
    if not candidates or (not prev_word and not next_word):
        return {c: 0.0 for c in candidates}

    prefix = prev_word if prev_word else None
    suffix = next_word if next_word else None

    masked_text = f"{prefix} {BERT_TOKENIZER.mask_token} {suffix}".strip() # Create masked text with BERT's mask token


    inputs = BERT_TOKENIZER(masked_text, return_tensors="pt") # Convert to PyTorch tensors
    mask_token_index = torch.where(
        inputs["input_ids"][0] == BERT_TOKENIZER.mask_token_id
    )[0] # Generate 1D index tensor where the mask token appears in the tokenized input

    # Return zero scores if the mask token is not found in the tokenized input or if there are multiple occurrences of the mask token (ambiguous context)
    if len(mask_token_index) == 0:
        # No [MASK] token found
        return {c: 0.0 for c in candidates}
    
    elif len(mask_token_index) > 1:
        # Ambiguous: multiple [MASK] tokens found
        return {c: 0.0 for c in candidates}

    else:
        # Get the index of the first occurrence of the mask token in the tokenized input
        mask_idx = mask_token_index[0].item()

    # Compute BERT output logits for the masked token position
    # Resource: https://medium.com/@atri_iiita/fine-tuning-bert-for-text-classification-fcdc037637b5 
    with torch.no_grad():
        outputs = BERT_MODEL(**inputs)
        logits = outputs.logits[0, mask_idx]
        probs = torch.softmax(logits, dim=-1)

    # Assign scores to candidates based on their probabilities in the BERT output
    scores: dict[str, float] = {}
    for cand in candidates:
        sub_ids = BERT_TOKENIZER.encode(cand, add_special_tokens=False) 

        # Handling unknown tokens not present in BERT's vocabulary
        if not sub_ids:
            scores[cand] = 0.0
            continue

        # Compute the average probability of the candidate's subword tokens in the BERT output
        # i.e., if a candidate is tokenized into multiple subwords, we take the mean of their probabilities
        cand_prob = sum(float(probs[id].item()) for id in sub_ids) / len(sub_ids)
        scores[cand] = cand_prob

    return scores

def score_single_word_context(word: str,prev_word: str | None, next_word: str | None):
    """
    Return BERT masked-token context score for a single word.
    """
    # BERT context score for the single word in its surrounding context
    bert_ctx = bert_context_scores([word], prev_word, next_word).get(word, 0.0)
    
    # Corpus frequency-based bigram score normalized to [0, 1] for blending with BERT score
    bi_norm = min(bigram_score(prev_word, word, next_word) / MAX_BIGRAM_SCORE, 1.0)
    
    return bert_ctx, bi_norm


def get_candidates(token, prev_word, next_word, max_dist=2, limit=5, max_pool: int = 50):
    """
    Generate candidate corrections for a given token based on edit distance,
    """
    t_len = len(token)
    raw_matches: list[tuple[str, int]] = [] # Candidate word with distance

    # Collect VOCAB words within edit distance (<= max_dist)
    for cand in VOCAB:
        if cand == token or abs(len(cand) - t_len) > max_dist:
            continue
        dist = DL_min_edit_distance(token, cand)
        if 1 <= dist <= max_dist:
            raw_matches.append((cand, dist))

    if not raw_matches:
        return []

    # Sort preliminarily by edit distance, unigram frequency, alphabetical order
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


        # Compute for combined score from context, prior, bigram and edit distance
        combined_score = (ctx * 2.5) + (freq_prior * 0.15) + (bi_norm * 0.5) - (0.25 * dist)
        ranked_candidates.append({
            "word": cand,
            "edit_distance": dist,
            "context_score": round(ctx, 5),
            "bigram_score": round(bi_norm, 5),
            "frequency": UNIGRAM_COUNTS[cand],
            "combined_score": round(combined_score, 4),
        })

        ranked_candidates.sort(
                key=lambda x: (
                    x["edit_distance"],
                    -x["combined_score"],
                    -x["context_score"],
                    -x["frequency"],
                )
            )
    top = ranked_candidates[:limit]

    return top


_DECIMAL_NUMBER_RE = re.compile(r"(?=.*\.)(?=.*\d)[0-9.,+-]+")

def analyze_text(text: str):
    """
    Detect non-word & real-word errors.
    Returns a list of detected errors with their positions and suggested corrections.
    """

    word_entries = [] 
    cursor = 0

    for token in word_tokenize(text):
        # Clean the token by lowercasing and stripping leading/trailing apostrophes
        cleaned = token.lower().strip("'")
        
        if not cleaned:
            # Detect empty token and skip them
            continue

        # Compute for the start and end positions (for highlighting the errors)
        start = text.find(token, cursor)
        
        if start == -1: # No match found, try case-insensitive search
            start = text.lower().find(token.lower(), cursor)

        start = cursor if start == -1 else start
        end = start + len(token)
        cursor = end

        word_entries.append({"token": token, "clean": cleaned, "start": start, "end": end})

    errors = []

    for i, w in enumerate(word_entries):
        clean = w["clean"]
        
        if not clean or (len(clean) == 1 and clean not in {"a", "i"}) or clean.isnumeric():
            continue

        prev_w = word_entries[i - 1]["clean"] if i > 0 else None
        next_w = word_entries[i + 1]["clean"] if i + 1 < len(word_entries) else None

        # For non-word errors - check if the cleaned token is in the vocabulary
        if clean not in VOCAB:
            suggestions = get_candidates(clean, prev_w, next_w, max_dist=2, limit=3)
            errors.append({
                "word": w["token"],
                "type": "non-word",
                "start": w["start"],
                "end": w["end"],
                "suggestions": suggestions,
            })

        elif not _DECIMAL_NUMBER_RE.search(clean):
            # For real-word errors - check bigram context
            if prev_w or next_w:
                current_ctx, current_bi = score_single_word_context(clean, prev_w, next_w)
                # print(f"Context Score:{current_ctx} | Bigram Score: {current_bi}\n")
                
                # Check for weak context (low bigram probability) and suggest alternatives if available
                if (current_ctx < 0.1 or current_bi < 0.1):
                    neighbors = get_candidates(clean, prev_w, next_w, max_dist=1, limit=3)

                    better_alts = [
                        c for c in neighbors
                        if c["context_score"] > current_ctx * 3
                        and (c["context_score"] > 0.002 or c["bigram_score"] > current_bi * 2)
                    ]

                    if better_alts:
                        errors.append({
                            "word": w["token"],
                            "type": "real-word",
                            "start": w["start"],
                            "end": w["end"],
                            "suggestions": better_alts[:3],
                        })

    return errors


if __name__ == "__main__":
    initialization(PUBMED_TRAIN_PATH)

    sample_texts = [

        """When used with stndard diagnostic testing , point-of-care ultrasonography 
        might improve the proportion of patinets admitted with respiratory symptoms who 
        are correctly diagnosed 4 h after admission to the emergency department .
        """,

        """This was a plot study of an assessor-blinded , randomized 
        , parallel-group trail in 2 independent university-based outpatient clinics""",

        """These resulted in 75.5 % and 92.9 % dose reduction
        """
    ]

    for idx, sample in enumerate(sample_texts, start=1):
        print(f"\n--- Sample {idx} ---")
        print("Input Text:", sample)
        
        detected = analyze_text(sample)
        for err in detected:
            print(
                f"  [{err['type']}] '{err['word']}') \n "
                f"\tSuggestions: {[s['word'] for s in err['suggestions']]}")