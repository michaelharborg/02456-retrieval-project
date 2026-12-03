from math import log2
from src.data_utils.query import Query

def precision(rel: list[bool], k: int) -> float:
    p = sum(rel[:k]) / k
    return p

def recall(rel: list[bool], n_rel: int, k: int) -> float:
    r= sum(rel[:k]) / n_rel

    return r


def hit_rate(rel: list[bool], k: int) -> float:
    hr = float(any(rel[:k]))
    return hr

def reciprocal_rank(rel: list[bool], k: int) -> float:
    for rank, is_relevant in enumerate(rel[:k], start=1):
        if is_relevant:
            rr = 1 / rank
            return rr               
    return 0.0

def ndcg(rel: list[bool], n_rel: int, k: int) -> float:
    dcg = sum(1 / log2(i + 2) for i, is_relevant in enumerate(rel[:k]) if is_relevant)
    ideal_dcg = sum(1 / log2(i + 2) for i in range(min(n_rel, k)))     # Tots els rellevants a dalt de tot. Si n_rel > k només n'hi caben k
    
    n= dcg / ideal_dcg
    return n

def evaluate_relevancies(rel: list[list[bool]], n_rel: list[int], ks=(1, 5, 10, 100)) -> dict:
    scores = {f"{name}@{k}": 0.0 for name in ["P", "R", "Hit", "MRR", "nDCG"] for k in ks}
    n_queries = 0

    for query_relevancies, query_n_relevant in zip(rel, n_rel):
        if query_n_relevant == 0:
            continue                           
        n_queries += 1
        for k in ks:
            scores[f"P@{k}"] += precision(query_relevancies, k)
            scores[f"R@{k}"] += recall(query_relevancies, query_n_relevant, k)
            scores[f"Hit@{k}"] += hit_rate(query_relevancies, k)
            scores[f"MRR@{k}"] += reciprocal_rank(query_relevancies, k)
            scores[f"nDCG@{k}"] += ndcg(query_relevancies, query_n_relevant, k)

    for key in scores:
        scores[key] /= n_queries
    scores["num_queries"] = n_queries
    return scores

def calculateRecall(rel: list[bool], query: Query):
    rec=sum(rel) / min(len(rel), query.getNumberOfRelevantDocuments())
    return rec

def Evaluate(rel: list[list[bool]], queries: list[Query], ks=None):
    assert len(rel) == len(queries), 'The number of relevant passages must match the number of queries'
    if ks is None:
        ks = [len(rel[0])]
    n_rel = [query.getNumberOfRelevantDocuments() for query in queries]
    scores = evaluate_relevancies(rel, n_rel, ks)

    total_recall = sum(calculateRecall(r, q) for r, q in zip(rel, queries))
    scores["recall"] = total_recall / len(queries)
    return scores
