import random
from math import log2
from pytest import approx
from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate, evaluate_relevancies

RELS = [[False, True, False, True, False], [True, False, False, False, False]]
N_RELS = [2, 1]


def test_metrics_computed_by_hand():
    punt = evaluate_relevancies(RELS, N_RELS, ks=[1, 3, 5])
    
    assert punt['P@1'] == approx(0.5)
    assert punt['P@3'] == approx(1 / 3)
    assert punt['P@5'] == approx((2 / 5 + 1 / 5) / 2)
    
    assert punt['R@1'] == approx(0.5)
    assert punt['R@3'] == approx(0.75)
    assert punt['R@5'] == approx(1.0)
    
    assert punt['Hit@1'] == approx(0.5)
    
    assert punt['MRR@1'] == approx(0.5)
    assert punt['MRR@5'] == approx(0.75)

    ndcg_query1 = (1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3))
    assert punt['nDCG@5'] == approx((ndcg_query1 + 1) / 2)


def test_edge_cases():
    assert evaluate_relevancies([[True]], [1], ks=[1])['MRR@1'] == 1.0
    
    assert evaluate_relevancies([[]], [1], ks=[10])['R@10'] == 0.0
    assert evaluate_relevancies([[True]], [1], ks=[10])['P@10'] == approx(0.1)

    punt = evaluate_relevancies([[True], [False]], [1, 0], ks=[1])
    assert punt['num_queries'] == 1


def test_random_ranking_recall():
    random.seed(0)
    n_docs, n_queries = 100, 5000
    relevancies = []
    for i in range(n_queries):
        ranking = [False] * n_docs
        ranking[random.randrange(n_docs)] = True
        relevancies.append(ranking)
    punt = evaluate_relevancies(relevancies, [1] * n_queries, ks=[10])
    assert punt['R@10'] == approx(0.1, abs=0.02)


def test_evaluate_keeps_old_recall():
    queries = [Query('a', 'q1', ['d2', 'd5']), Query('b', 'q2', ['d3'])]
    punt = Evaluate(RELS, queries)
    assert punt['MRR@5'] == approx(0.75)
    assert punt['recall'] == approx(1.0)
