"""Run the fixed 300/50 E5 baseline locally and save per-query results."""
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from inspect_embeddings import cosine_scores, embed, load_model
from inspect_ground_truth import load_dataset
from metrics import evaluate

KS = (1, 3, 5, 10)


def run():
    chunks, questions = load_dataset(size=300, overlap=50)
    tokenizer, session = load_model()
    docs = embed(["passage: " + c.page_content for c in chunks], tokenizer, session)
    rows = []
    for question in questions:
        # 기존 실습과 같은 방식으로 질문을 하나씩 임베딩한다.
        query = embed(["query: " + question["query"]], tokenizer, session)[0]
        scores = cosine_scores(docs, query)
        if not np.isfinite(scores).all():
            raise ValueError(question["id"])
        order = np.argsort(-scores, kind="stable")
        ranking = [f"C{i+1:02}" for i in order]
        groups = [item["alternatives"] for item in question["evidence"]]
        values = evaluate(ranking, groups, KS)
        gold = " + ".join(dict.fromkeys("/".join(g) for g in groups))
        rows.append(dict(id=question["id"], query=question["query"], gold=gold,
                         ranking=" ".join(ranking),
                         cosine=" ".join(f"{scores[i]:.6f}" for i in order), **values))
        print(question["id"], gold, "->", *ranking[:3], "OK" if values["Complete@3"] else "MISS")

    path = Path(__file__).with_name("baseline_e5_300_50.csv")
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} questions | {len(chunks)} chunks | MRR {mean(r['RR'] for r in rows):.4f}")
    print("K   Recall  Precision  nDCG  EvidenceRecall  Complete")
    for k in KS:
        names = ("Recall", "Precision", "nDCG", "EvidenceRecall", "Complete")
        print(k, *(f"{mean(r[f'{name}@{k}'] for r in rows):.4f}" for name in names))
    print(path.name)


if __name__ == "__main__":
    run()
