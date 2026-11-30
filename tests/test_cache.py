import numpy as np
import pytest

from src.retrievers.bm25 import BM25
from src.retrievers.tf_idf import TFIDF

DOCUMENTS = [
    {"text": ["the cat sat on the mat"], "document_id": ["d1"]},
    {"text": ["dogs chase the cat"], "document_id": ["d2"]},
    {"text": ["stock markets fell today"], "document_id": ["d3"]},
]
QUERIES = ["cat", "stock market"]


@pytest.mark.parametrize("make", [lambda **kw: TFIDF(DOCUMENTS, **kw), lambda **kw: BM25(DOCUMENTS, **kw)])
def test_cached_retriever_matches_fresh_build(tmp_path, make):
    fresh = make()
    make(cache_dir=str(tmp_path))  # first run writes the cache
    cached = make(cache_dir=str(tmp_path))  # second run loads it
    assert len(list(tmp_path.iterdir())) == 1
    assert np.allclose(cached.CalculateScores(QUERIES), fresh.CalculateScores(QUERIES))


def test_changed_bm25_setting_uses_a_new_cache_file(tmp_path):
    BM25(DOCUMENTS, k1=1.5, cache_dir=str(tmp_path))
    BM25(DOCUMENTS, k1=0.9, cache_dir=str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 2
