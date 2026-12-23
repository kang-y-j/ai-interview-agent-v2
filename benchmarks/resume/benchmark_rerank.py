"""Offline comparison on the same questions, with full-rank RR and top-3 delivery."""
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from inspect_embeddings import cosine_scores, embed, load_model
from inspect_ground_truth import load_dataset
from metrics import evaluate

ROOT = Path(__file__).resolve().parent


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(rerank, label):
    chunks, questions = load_dataset(300, 50)
    texts = [c.page_content for c in chunks]
    with (ROOT / "baseline_e5_300_50.csv").open(encoding="utf-8-sig") as stream:
        old = {r["id"]: r for r in csv.DictReader(stream)}
    tokenizer, model = load_model()
    docs = embed(["passage: " + t for t in texts], tokenizer, model)

    def retrieve(query):
        vector = embed(["query: " + query], tokenizer, model)[0]
        scores = cosine_scores(docs, vector)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid E5 scores")
        return np.argsort(-scores, kind="stable").tolist(), scores

    def ids(order):
        return [f"C{i+1:02}" for i in order]

    warmup = questions[0]["query"]
    retrieve(warmup)
    rerank(warmup, texts[0])
    rows = []
    for q in questions:
        query = q["query"]
        start = perf_counter()
        order, scores = retrieve(query)
        retrieval_ms = (perf_counter() - start) * 1000
        previous = old[q["id"]]
        if previous["query"] != query or ids(order) != previous["ranking"].split():
            raise ValueError(f"Baseline changed: {q['id']}")
        # One pair per inference keeps quantization independent of the candidate pool.
        times, logits = [], {}
        for i in order:
            start = perf_counter()
            logits[i] = rerank(query, texts[i])
            times.append((perf_counter() - start) * 1000)
        if not np.isfinite(list(logits.values())).all():
            raise ValueError("Invalid reranker scores")
        for n in (0, 5, 10, len(chunks)):
            # For RR retain the E5 tail. Direct scoring uses original PDF order for ties.
            direct = n == len(chunks)
            pool = list(range(n)) if direct else order[:n]
            ranked = sorted(pool, key=lambda i: -logits[i]) + order[n:]
            groups = [e["alternatives"] for e in q["evidence"]]
            metrics = evaluate(ids(ranked), groups, (1, 3))
            if not n:
                for name, value in metrics.items():
                    if not np.isclose(value, float(previous[name])):
                        raise ValueError(f"Baseline metric changed: {name}")
            method = f"{label}_all" if direct else (f"E5_{label}_{n}" if n else "E5")
            rows.append(dict(id=q["id"], method=method, query=query, gold=previous["gold"],
                             ranking=" ".join(ids(ranked)),
                             scores=" ".join(f"{(logits[i] if n else scores[i]):.6f}"
                                             for i in ranked[:n or len(chunks)]),
                             estimated_ms=(0 if direct else retrieval_ms) + sum(times[:n]),
                             **metrics))
        print(q["id"], *[r["ranking"][:11] for r in rows[-4:]], flush=True)
    summary = []
    for method in dict.fromkeys(r["method"] for r in rows):
        subset = [r for r in rows if r["method"] == method]
        averages = {("MRR" if k == "RR" else k): mean(r[k] for r in subset)
                    for k in [*metrics, "estimated_ms"]}
        summary.append(dict(method=method, **averages))
        print(method, {k: round(v, 4) for k, v in averages.items()})
    prefix = "rerank_bge" if label == "BGE" else "rerank"
    save(f"{prefix}_details.csv", rows)
    save(f"{prefix}_summary.csv", summary)


def keyword_scorer():
    """Local lexical comparison using character 2-4 grams, fitted on chunks only."""
    from functools import lru_cache
    from sklearn.feature_extraction.text import TfidfVectorizer

    chunks, _ = load_dataset(300, 50)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    docs = vectorizer.fit_transform([c.page_content for c in chunks])
    positions = {c.page_content: i for i, c in enumerate(chunks)}

    @lru_cache(maxsize=1)
    def encode(query):
        return vectorizer.transform([query])

    def score(query, text):
        return float(docs[positions[text]].multiply(encode(query)).sum())

    return score


def bge_scorer():
    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    folder = Path(snapshot_download("onnx-community/bge-reranker-v2-m3-ONNX",
                                    revision="6f5ff65298512715a1e669753bc754d2bc8f367b",
                                    local_files_only=True))
    print("BGE revision", folder.name)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    session = ort.InferenceSession(str(folder / "onnx/model_quantized.onnx"), opts,
                                   providers=["CPUExecutionProvider"])

    def score(query, text):
        pair = tokenizer.encode(query, text)
        if len(pair.ids) > 512:
            raise ValueError("Pair exceeds 512 tokens")
        fields = dict(input_ids=pair.ids, attention_mask=pair.attention_mask,
                      token_type_ids=pair.type_ids)
        inputs = {i.name: np.asarray([fields[i.name]], dtype=np.int64)
                  for i in session.get_inputs()}
        return float(session.run(None, inputs)[0].item())

    return score


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tfidf", "bge"], required=True)
    args = parser.parse_args()
    if args.model == "bge":
        run(bge_scorer(), "BGE")
    else:
        run(keyword_scorer(), "TFIDF")
