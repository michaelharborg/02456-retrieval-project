"""Evaluate TF-IDF and tune BM25 on validation data before scoring the test set."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate
from src.retrievers.bm25 import BM25
from src.retrievers.tf_idf import TFIDF

KS = (1, 5, 10, 20)


def get_queries(corpus, split):
    data = getattr(corpus, split)
    queries = []
    for text, query_id in zip(data["question"], data["query_id"]):
        queries.append(Query(text, query_id, corpus.relevant_ids[query_id]))
    if not queries:
        raise ValueError(f"The {split} split has no queries")
    for query in queries:
        if query.getNumberOfRelevantDocuments() == 0:
            raise ValueError(f"Query {query.id} has no relevant documents")
    return queries


def ndcg(relevancies, query):
    score = 0.0
    for rank, hit in enumerate(relevancies, start=1):
        if hit:
            score += 1 / math.log2(rank + 1)
    ideal = 0.0
    for rank in range(1, min(len(relevancies), query.getNumberOfRelevantDocuments()) + 1):
        ideal += 1 / math.log2(rank + 1)
    return score / ideal if ideal else 0.0


def evaluate(retriever, queries):
    start = time.perf_counter()
    texts = [query.getQuery() for query in queries]
    retrieved = retriever.Lookup(queries=texts, k=max(KS))
    relevancies = []
    for query, documents in zip(queries, retrieved):
        relevancies.append([query.isDocumentRelevant(document) for document in documents])

    scores = {}
    for k in KS:
        rows = [row[:k] for row in relevancies]
        values = Evaluate(rows, queries, k=k)
        # Older branches do not include nDCG in Evaluate.
        if "ndcg" not in values:
            values["ndcg"] = sum(ndcg(row, query) for row, query in zip(rows, queries)) / len(queries)
        values["hit"] = sum(any(row) for row in rows) / len(queries)
        scores[k] = values
    return scores, time.perf_counter() - start


def write_scores(path, dataset, method, split, k1, b, n_queries, n_passages, scores, index_seconds, eval_seconds):
    fields = ["dataset", "method", "k1", "b", "split", "n_queries", "n_passages", "k",
              "recall", "precision", "mrr", "ndcg", "hit", "index_seconds", "eval_seconds"]
    exists = path.exists()
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        for k, values in scores.items():
            writer.writerow({"dataset": dataset, "method": method, "k1": k1, "b": b,
                             "split": split, "n_queries": n_queries, "n_passages": n_passages,
                             "k": k, "index_seconds": index_seconds, "eval_seconds": eval_seconds,
                             **values})


def fingerprint(documents, corpus):
    digest = hashlib.sha256()
    for row in documents:
        digest.update((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode())
    for split in ("train", "val", "test"):
        for query in get_queries(corpus, split):
            row = [split, query.id, query.getQuery(), query.relevant_document_ids]
            digest.update((json.dumps(row, ensure_ascii=False) + "\n").encode())
    return digest.hexdigest()


def command_output(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def run_dataset(name, base_path, output, k1_values, b_values):
    start = time.perf_counter()
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    cache = base_path / "retrieval_data" / name
    if not (cache / "relevant_ids.json").is_file():
        raise FileNotFoundError(f"Prepared dataset not found: {cache}. Prepare it before running this script.")
    corpus = Corpus(name, str(base_path / "retrieval_data"))
    documents = corpus.all_documents
    val_queries = get_queries(corpus, "val")
    n_passages = documents.num_rows
    if n_passages == 0:
        raise ValueError("The document corpus is empty")

    metadata = {
        "dataset": name, "base_path": str(base_path), "n_passages": n_passages,
        "n_validation_queries": len(val_queries), "data_sha256": fingerprint(documents, corpus),
        "selection": "validation nDCG@10; ties use MRR@10, then grid order",
        "recall_definition": "hits / min(number of returned documents, number of gold documents)",
        "k1_values": k1_values, "b_values": b_values,
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short"]),
        "python": sys.version, "finished": False,
    }
    metadata_path = folder / "run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"\n{name}: {n_passages} passages, {len(val_queries)} validation queries", flush=True)

    index_start = time.perf_counter()
    retriever = TFIDF(documents=documents)
    index_seconds = time.perf_counter() - index_start
    tf_scores, seconds = evaluate(retriever, val_queries)
    write_scores(folder / "validation.csv", name, "tf-idf", "val", "", "", len(val_queries),
                 n_passages, tf_scores, index_seconds, seconds)
    del retriever
    print(f"TF-IDF validation nDCG@10={tf_scores[10]['ndcg']:.4f}", flush=True)

    best_params = None
    best_rank = None
    validation = {}
    for k1 in k1_values:
        for b in b_values:
            index_start = time.perf_counter()
            retriever = BM25(documents=documents, k1=k1, b=b)
            index_seconds = time.perf_counter() - index_start
            scores, seconds = evaluate(retriever, val_queries)
            del retriever
            validation[(k1, b)] = scores
            write_scores(folder / "validation.csv", name, "bm25", "val", k1, b, len(val_queries),
                         n_passages, scores, index_seconds, seconds)
            rank = (scores[10]["ndcg"], scores[10]["mrr"])
            print(f"BM25 k1={k1} b={b}: val nDCG@10={rank[0]:.4f}, MRR@10={rank[1]:.4f}", flush=True)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_params = (k1, b)

    metadata["best_bm25"] = {"k1": best_params[0], "b": best_params[1],
                             "validation_ndcg_at_10": best_rank[0], "validation_mrr_at_10": best_rank[1]}
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Selected BM25: k1={best_params[0]}, b={best_params[1]}. Starting final evaluation.", flush=True)

    test_queries = get_queries(corpus, "test")
    test_cache = {}
    methods = [("tf-idf", None), ("bm25-default", (1.5, 0.75)), ("bm25-tuned", best_params)]
    for method, params in methods:
        if params is not None and params in test_cache:
            scores, index_seconds, seconds = test_cache[params]
        else:
            index_start = time.perf_counter()
            if params is None:
                retriever = TFIDF(documents=documents)
            else:
                retriever = BM25(documents=documents, k1=params[0], b=params[1])
            index_seconds = time.perf_counter() - index_start
            # The fixed default may be outside a custom search grid.
            if params is not None and params not in validation:
                val_scores, val_seconds = evaluate(retriever, val_queries)
                write_scores(folder / "validation.csv", name, method, "val", params[0], params[1],
                             len(val_queries), n_passages, val_scores, index_seconds, val_seconds)
            scores, seconds = evaluate(retriever, test_queries)
            del retriever
            if params is not None:
                test_cache[params] = (scores, index_seconds, seconds)
        k1, b = params if params is not None else ("", "")
        write_scores(folder / "test.csv", name, method, "test", k1, b, len(test_queries),
                     n_passages, scores, index_seconds, seconds)
        print(f"{method}: test nDCG@10={scores[10]['ndcg']:.4f}, MRR@10={scores[10]['mrr']:.4f}", flush=True)

    metadata["n_test_queries"] = len(test_queries)
    metadata["seconds"] = time.perf_counter() - start
    metadata["finished"] = True
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Saved results: {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fiqa", "squad", "both"), default="fiqa")
    parser.add_argument("--base-path", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k1", nargs="+", type=float, default=[0.9, 1.5, 2.0])
    parser.add_argument("--b", nargs="+", type=float, default=[0.4, 0.75, 1.0])
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in args.k1):
        parser.error("k1 must be finite and positive")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in args.b):
        parser.error("b must be between 0 and 1")
    datasets = ["fiqa", "squad"] if args.dataset == "both" else [args.dataset]
    for name in datasets:
        if (args.output_dir / name).exists():
            parser.error(f"Output already exists: {args.output_dir / name}. Choose another output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    packages = command_output([sys.executable, "-m", "pip", "freeze"])
    (args.output_dir / "requirements.txt").write_text((packages or "unavailable") + "\n")
    for name in datasets:
        run_dataset(name, args.base_path.resolve(), args.output_dir, args.k1, args.b)


if __name__ == "__main__":
    main()
