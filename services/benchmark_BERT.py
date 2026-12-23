import json
import random
import re
import time
from pathlib import Path

from nltk.tokenize import word_tokenize

import services.spell_checker_BERT as sc

INJECTED_TXT_PATH = Path("benchmark_injected_sentences.txt")

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
TEST_TXT_PATH = Path("PubMed_20k_RCT/test_v2.txt")
BENCHMARK_JSON = Path("benchmark_set.json")

# Populated by bind_corpus_globals() after sc.init_corpus_resources(...)
VOCAB = set()
UNIGRAM_COUNTS = {}
TOTAL_UNIGRAMS = 1
BIGRAM_COUNTS = {}
PREV_WORD_COUNTS = {}
DL_min_edit_distance = sc.DL_min_edit_distance
bigram_score = sc.bigram_score


def bind_corpus_globals() -> None:
    """Bind benchmark helpers to the populated globals inside spell_checker."""
    global VOCAB, UNIGRAM_COUNTS, TOTAL_UNIGRAMS, BIGRAM_COUNTS, PREV_WORD_COUNTS
    global DL_min_edit_distance, bigram_score

    VOCAB = sc.VOCAB
    UNIGRAM_COUNTS = sc.UNIGRAM_COUNTS
    TOTAL_UNIGRAMS = sc.TOTAL_UNIGRAMS
    BIGRAM_COUNTS = sc.BIGRAM_COUNTS
    PREV_WORD_COUNTS = sc.PREV_WORD_COUNTS
    DL_min_edit_distance = sc.DL_min_edit_distance
    bigram_score = sc.bigram_score


def load_test_sentences(filepath: Path, limit: int | None = None) -> list[str]:
    """Load held-out sentences from a PubMed-style .txt or plain line-delimited .txt."""
    path = Path(filepath)
    sentences: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("###"):
                continue

            parts = line.split("\t", maxsplit=1)
            sentence = parts[1].strip() if len(parts) > 1 else parts[0]

            if sentence:
                sentences.append(sentence)
                if limit is not None and len(sentences) >= limit:
                    break

    return sentences


def _mutate_non_word(word: str, rng: random.Random) -> str:
    """Apply a single character edit to produce an OOV non-word typo."""
    ops = ["transpose", "delete", "substitute", "insert"]
    op = rng.choice(ops)
    chars = list(word)

    if op == "transpose" and len(chars) >= 2:
        i = rng.randrange(len(chars) - 1)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif op == "delete" and len(chars) >= 4:
        i = rng.randrange(len(chars))
        del chars[i]
    elif op == "substitute":
        i = rng.randrange(len(chars))
        choices = [c for c in ALPHABET if c != chars[i]]
        chars[i] = rng.choice(choices)
    else:  # insert
        i = rng.randrange(len(chars) + 1)
        chars.insert(i, rng.choice(ALPHABET))

    return "".join(chars)


def _find_real_word_replacement(
    word: str,
    prev_word: str | None,
    next_word: str | None,
    rng: random.Random,
    max_checks: int = 400,
) -> str | None:
    """Find a VOCAB word at DL edit distance 1 with weaker local bigram context."""
    orig_bi = bigram_score(prev_word, word, next_word)
    candidates = [
        w for w in VOCAB
        if w != word
        and w.isalpha()
        and abs(len(w) - len(word)) <= 1
        and DL_min_edit_distance(word, w) == 1
    ]
    if not candidates:
        return None

    rng.shuffle(candidates)
    for cand in candidates[:max_checks]:
        if bigram_score(prev_word, cand, next_word) < orig_bi * 0.5:
            return cand
    return None


def inject_errors_for_benchmark(
    text: str,
    mode: str = "mixed",          # "non-word" | "real-word" | "mixed" | "clean"
    max_errors: int = 2,
    seed: int = 42,
) -> dict:
    """Inject synthetic spelling errors into a single sentence with character spans."""
    rng = random.Random(seed)
    if mode == "clean" or max_errors <= 0:
        return {"text": text, "errors": []}

    raw_tokens = word_tokenize(text)
    spans: list[dict] = []
    cursor = 0
    for raw in raw_tokens:
        cleaned = raw.lower().strip("'")
        start = text.find(raw, cursor)
        if start == -1:
            start = text.lower().find(raw.lower(), cursor)
        if start == -1:
            continue
        end = start + len(raw)
        cursor = end
        if re.fullmatch(r"[A-Za-z]+", raw) and len(cleaned) >= 4 and cleaned in VOCAB:
            spans.append({"raw": raw, "clean": cleaned, "start": start, "end": end})

    if not spans:
        return {"text": text, "errors": []}

    indices = list(range(len(spans)))
    rng.shuffle(indices)

    mutated_text = text
    offset_shift = 0
    injected_errors: list[dict] = []
    used_positions: list[tuple[int, int]] = []

    for idx in indices:
        if len(injected_errors) >= max_errors:
            break

        sp = spans[idx]
        adj_start = sp["start"] + offset_shift
        adj_end = sp["end"] + offset_shift

        if any(not (adj_end + 1 < s or adj_start - 1 > e) for s, e in used_positions):
            continue

        prev_w = spans[idx - 1]["clean"] if idx > 0 else None
        next_w = spans[idx + 1]["clean"] if idx + 1 < len(spans) else None

        chosen_type = mode
        if mode == "mixed":
            chosen_type = "non-word" if len(injected_errors) % 2 == 0 else "real-word"

        replacement: str | None = None
        if chosen_type == "non-word":
            for _ in range(15):
                cand = _mutate_non_word(sp["clean"], rng)
                if cand not in VOCAB and cand.isalpha():
                    replacement = cand
                    break
        elif chosen_type == "real-word":
            replacement = _find_real_word_replacement(sp["clean"], prev_w, next_w, rng)

        if not replacement:
            continue

        if sp["raw"][0].isupper():
            replacement = replacement.capitalize()

        mutated_text = mutated_text[:adj_start] + replacement + mutated_text[adj_end:]
        new_end = adj_start + len(replacement)

        injected_errors.append({
            "start": adj_start,
            "end": new_end,
            "target": sp["clean"],
            "type": chosen_type,
        })
        used_positions.append((adj_start, new_end))
        offset_shift += len(replacement) - (adj_end - adj_start)

    injected_errors.sort(key=lambda e: e["start"])
    return {"text": mutated_text, "errors": injected_errors}


def build_benchmark_dataset(
    test_texts: list[str],
    clean_ratio: float = 0.25,
    max_errors_per_text: int = 1,
    seed: int = 42,
) -> list[dict]:
    """Build a benchmark dataset mixing clean controls, non-word, and real-word errors."""
    rng = random.Random(seed)
    dataset = []

    for i, text in enumerate(test_texts):
        sample_seed = rng.randint(0, 10**9)
        if rng.random() < clean_ratio:
            mode = "clean"
        elif i % 2 == 0:
            mode = "non-word"
        else:
            mode = "real-word"

        dataset.append(
            inject_errors_for_benchmark(
                text=text,
                mode=mode,
                max_errors=max_errors_per_text,
                seed=sample_seed,
            )
        )

    return dataset


def save_benchmark_set(dataset: list[dict], path: Path = BENCHMARK_JSON) -> None:
    path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")


def load_benchmark_set(path: Path = BENCHMARK_JSON) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def f_beta_score(precision: float, recall: float, beta: float = 1.0) -> float:
    if precision + recall == 0:
        return 0.0
    beta_sq = beta ** 2
    return (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f_beta_score(precision, recall, 1.0), 4),
        "f0_5": round(f_beta_score(precision, recall, 0.5), 4),
    }


def evaluate_predictions(gold_errors: list[dict], pred_errors: list[dict]) -> dict[str, dict[str, float]]:
    gold_spans = {(g["start"], g["end"]) for g in gold_errors}
    pred_spans = {(p["start"], p["end"]) for p in pred_errors}
    det_prf = compute_prf(
        len(gold_spans & pred_spans),
        len(pred_spans - gold_spans),
        len(gold_spans - pred_spans),
    )

    gold_corr = {(g["start"], g["end"], g["target"].lower()) for g in gold_errors}
    pred_corr = {
        (p["start"], p["end"], p["suggestions"][0]["word"].lower())
        for p in pred_errors
        if p.get("suggestions")
    }
    corr_prf = compute_prf(
        len(gold_corr & pred_corr),
        len(pred_corr - gold_corr),
        len(gold_corr - pred_corr),
    )
    return {"detection": det_prf, "correction_top1": corr_prf}


def ranking_metrics(gold_errors: list[dict], pred_errors: list[dict], ks=(1, 3, 5)) -> dict[str, float]:
    pred_by_span = {(p["start"], p["end"]): p for p in pred_errors}
    hits = {k: 0 for k in ks}
    rr = []
    for g in gold_errors:
        target = g["target"].lower()
        pred = pred_by_span.get((g["start"], g["end"]))
        ranked = [s["word"].lower() for s in (pred.get("suggestions") if pred else [])]
        for k in ks:
            if target in ranked[:k]:
                hits[k] += 1
        rr.append(1.0 / (ranked.index(target) + 1) if target in ranked else 0.0)
    n = len(gold_errors) or 1
    out = {f"top_{k}_acc": round(hits[k] / n, 4) for k in ks}
    out["mrr"] = round(sum(rr) / n, 4)
    return out


def benchmark_model(dataset: list[dict], analyze_fn, model_name: str) -> dict:
    all_gold, all_pred = [], []
    t0 = time.perf_counter()
    for sample in dataset:
        preds = analyze_fn(sample["text"])
        all_gold.extend(sample["errors"])
        all_pred.extend(preds)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    n_texts = len(dataset) or 1

    report = {
        "model": model_name,
        "num_samples": len(dataset),
        "total_gold_errors": len(all_gold),
        "latency_ms_per_text": round(elapsed_ms / n_texts, 2),
        "overall_prf": evaluate_predictions(all_gold, all_pred),
        "overall_ranking": ranking_metrics(all_gold, all_pred),
    }
    for err_type in ("non-word", "real-word"):
        sub = [g for g in all_gold if g["type"] == err_type]
        if sub:
            report[f"{err_type}_ranking"] = ranking_metrics(sub, all_pred)
    return report


def save_injected_texts(
    dataset: list[dict],
    path: Path = INJECTED_TXT_PATH,
    include_metadata: bool = False,
) -> None:
    """Write the error-injected sentences from the benchmark dataset to a .txt file."""
    lines: list[str] = []
    for i, sample in enumerate(dataset, start=1):
        text = sample["text"]
        if include_metadata:
            err_summary = ", ".join(
                f"{e['type']}:{e['target']}@{e['start']}:{e['end']}"
                for e in sample.get("errors", [])
            )
            lines.append(f"[{i}] {text}\t# {err_summary or 'clean'}")
        else:
            lines.append(text)

    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

if __name__ == "__main__":
    sc.init_corpus_resources(sc.PUBMED_TRAIN_PATH)
    bind_corpus_globals()

    if BENCHMARK_JSON.exists():
        benchmark_set = load_benchmark_set(BENCHMARK_JSON)
    else:
        held_out_texts = load_test_sentences(TEST_TXT_PATH, limit=1500)
        benchmark_set = build_benchmark_dataset(
            held_out_texts,
            clean_ratio=0.25,
            max_errors_per_text=1,
            seed=42,
        )
        save_benchmark_set(benchmark_set, BENCHMARK_JSON)
    save_injected_texts(benchmark_set, INJECTED_TXT_PATH, include_metadata=False)
    report = benchmark_model(benchmark_set, sc.analyze_text, "BERT + Bigram")
    print(json.dumps(report, indent=2))