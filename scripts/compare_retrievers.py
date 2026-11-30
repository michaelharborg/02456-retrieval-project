"""Show what TF-IDF, BM25 and DPR return for individual questions, next to the gold answers.

    python scripts/compare_retrievers.py                         # 3 random test questions
    python scripts/compare_retrievers.py --index 12 40           # specific test questions
    python scripts/compare_retrievers.py --find dpr-wins         # questions DPR gets right and BM25 misses
    python scripts/compare_retrievers.py --query "How do index funds work?"
    python scripts/compare_retrievers.py --interactive           # type a question, or a test index, or r

Gold answers are labelled G1, G2, ... and highlighted wherever they show up in a top-k list.
A custom --query has no gold answers, so nothing is highlighted for it.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GREEN, BOLD, DIM, RESET = "\033[1;32m", "\033[1m", "\033[2m", "\033[0m"


def paint(text: str, style: str, enabled: bool) -> str:
    return f"{style}{text}{RESET}" if enabled else text


def shorten(text: str, chars: int) -> str:
    text = " ".join(text.split())
    return text if chars <= 0 or len(text) <= chars else text[:chars].rstrip() + " ..."


def show(question, gold_ids, texts, retrievers, k, chars, color, header):
    from src.data_utils.query import Query
    from src.evaluation.metrics import calculateNDCG

    label = {doc_id: f"G{i}" for i, doc_id in enumerate(gold_ids, 1)}
    print("\n" + "=" * 100)
    print(paint(header, BOLD, color))
    print(paint("QUESTION:", BOLD, color), shorten(question, 0))
    if gold_ids:
        print(paint(f"\nGOLD ANSWERS ({len(gold_ids)}):", BOLD, color))
        for doc_id in gold_ids:
            print(f"  [{label[doc_id]}] {shorten(texts[doc_id], chars)}")

    for name, retriever in retrievers.items():
        documents = retriever.Lookup([question], k=k)[0]
        ids = [document.GetId() for document in documents]
        relevant = [doc_id in label for doc_id in ids]
        summary = f"{name}, top {k}"
        if gold_ids:
            first = next((rank for rank, hit in enumerate(relevant, 1) if hit), None)
            ndcg = calculateNDCG(relevant, Query(question, "q", list(gold_ids)))
            summary += (f": {sum(relevant)}/{len(gold_ids)} gold answers found, "
                        f"first at rank {first if first else '-'}, nDCG@{k} = {ndcg:.3f}")
        print("\n" + paint(summary, BOLD, color))
        for rank, (doc_id, hit) in enumerate(zip(ids, relevant), 1):
            if hit:
                line = f"{rank:>3}. >>> CORRECT [{label[doc_id]}] {shorten(texts[doc_id], chars)}"
                print(paint(line, GREEN, color))
            else:
                print(f"{rank:>3}.     {shorten(texts[doc_id], chars)}")
        missed = [label[d] for d in gold_ids if d not in ids]
        if gold_ids and missed:
            print(paint(f"     not in top {k}: {', '.join(missed)}", DIM, color))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="fiqa", choices=("fiqa", "squad"))
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--base-path", default=".")
    parser.add_argument("--checkpoint", default="out/full/hf_mean", help="DPR checkpoint folder")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--methods", nargs="+", default=["tfidf", "bm25", "dpr"], choices=("tfidf", "bm25", "dpr"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--chars", type=int, default=300, help="characters shown per passage, 0 for all")
    parser.add_argument("--n", type=int, default=3, help="how many random questions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--index", type=int, nargs="+", help="question positions within the split")
    parser.add_argument("--find", choices=("dpr-wins", "bm25-wins", "both-miss"),
                        help="pick questions by outcome; needs bm25 and dpr")
    parser.add_argument("--query", help="your own question (no gold answers)")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--cache-dir", default=None,
                        help="where indexes/embeddings are cached (default <base-path>/retrieval_data/cache)")
    parser.add_argument("--no-cache", action="store_true", help="rebuild everything, save nothing")
    args = parser.parse_args()
    cache_dir = None if args.no_cache else (args.cache_dir or f"{args.base_path}/retrieval_data/cache")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    color = not args.no_color and "NO_COLOR" not in os.environ
    if color and os.name == "nt":
        os.system("")  # turns on ANSI colours in the Windows console

    import torch

    from src.data_utils.corpus import Corpus
    from src.retrievers.bm25 import BM25
    from src.retrievers.dpr import DPR
    from src.retrievers.tf_idf import TFIDF

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = Corpus(dataset_name=args.dataset, base_dir=f"{args.base_path}/retrieval_data")
    documents = corpus.all_documents
    queries = corpus.queries(args.split)
    texts = {doc_id[0]: text[0] for text, doc_id in zip(documents["text"], documents["document_id"])}

    retrievers = {}
    if "tfidf" in args.methods:
        print("loading TF-IDF (builds and caches on the first run) ...")
        retrievers["TF-IDF"] = TFIDF(documents=documents, cache_dir=cache_dir)
    if "bm25" in args.methods:
        print("loading BM25 (builds and caches on the first run) ...")
        retrievers["BM25"] = BM25(documents=documents, k1=1.5, b=0.75, cache_dir=cache_dir)
    if "dpr" in args.methods:
        if not (Path(args.checkpoint) / "meta.json").exists():
            print(f"no DPR checkpoint at {args.checkpoint}, skipping DPR")
        else:
            print(f"loading DPR on {device} (encodes {len(texts)} passages and caches them on the first run) ...")
            retrievers["DPR"] = DPR.from_checkpoint(documents, args.checkpoint, batch_size=64, device=device,
                                                    cache_dir=cache_dir)

    def show_test_question(position: int) -> None:
        query = queries[position]
        show(query.getQuery(), query.relevant_document_ids, texts, retrievers, args.k, args.chars, color,
             f"{args.split} question #{position} ({query.id})")

    def show_custom(question: str) -> None:
        show(question, [], texts, retrievers, args.k, args.chars, color, "custom question")

    if args.interactive:
        print("\nType a question, a test question number, r for a random one, or press Enter to quit.")
        rng = random.Random(args.seed)
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if not line:
                break
            if line == "r":
                show_test_question(rng.randrange(len(queries)))
            elif line.isdigit() and int(line) < len(queries):
                show_test_question(int(line))
            else:
                show_custom(line)
        return

    if args.query:
        show_custom(args.query)
        return

    rng = random.Random(args.seed)
    if args.index:
        picks = args.index
    else:
        candidates = list(range(len(queries)))
        if args.find:
            if "BM25" not in retrievers or "DPR" not in retrievers:
                parser.error("--find needs both bm25 and dpr")
            rows = {}
            for name in ("BM25", "DPR"):
                results = retrievers[name].Lookup([q.getQuery() for q in queries], k=args.k)
                rows[name] = [any(q.isDocumentRelevant(d) for d in row) for q, row in zip(queries, results)]
            wanted = {"dpr-wins": (False, True), "bm25-wins": (True, False), "both-miss": (False, False)}[args.find]
            candidates = [i for i in candidates if (rows["BM25"][i], rows["DPR"][i]) == wanted]
            print(f"{len(candidates)} of {len(queries)} {args.split} questions match --find {args.find}")
        picks = rng.sample(candidates, min(args.n, len(candidates)))

    for position in picks:
        show_test_question(position)


if __name__ == "__main__":
    main()
