
from flask import Flask, jsonify, render_template, request
from pathlib import Path
import experiments.spell_checker_BERT_FINAL as bert_checker

app = Flask(__name__)

PUBMED_CORPUS_PATH = Path("PubMed_20k_RCT/train.txt")
bert_checker.initialization(PUBMED_CORPUS_PATH)


@app.route("/", endpoint="index")
@app.route("/spell-check", endpoint="spell_check")
def spell_check():
    return render_template("index.html", active_tab="spell_check")


@app.route("/about", endpoint="about")
def about():
    return render_template("about.html", active_tab="about")


@app.route("/api/check", methods=["POST"])
def api_check():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if len(text) > 500:
        return jsonify({"error": "Text exceeds the 500-character limit."}), 400

    return jsonify({"errors": bert_checker.analyze_text(text)})


@app.route("/api/corpus", methods=["GET"])
def api_corpus():
    vocab = bert_checker.VOCAB
    counts = bert_checker.UNIGRAM_COUNTS

    query = (request.args.get("q") or "").strip().lower()
    order = (request.args.get("order") or "freq_desc").strip().lower()

    words = list(vocab)
    if query:
        words = [w for w in words if query in w]

    if order == "freq_desc":
        words.sort(key=lambda w: (-counts[w], w))
    elif order == "desc":
        words.sort(key=lambda w: w, reverse=True)
    else:
        words.sort(key=lambda w: w)

    items = [{"word": w, "count": counts[w]} for w in words]
    return jsonify({
        "total_unique": len(vocab),
        "filtered_count": len(items),
        "words": items,
    })


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)