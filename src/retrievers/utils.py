import numpy as np
from src.retrievers.base_retriever import Retriever
from src.data_utils.query import Query

def retrieveTopK(model: Retriever, q: list[Query], k: int):

    batch_size = 256
    docs = model.index.GetDocuments()
    ids_retriv = []
    rel = []

    for start in range(0, len(q), batch_size):
        batch = q[start:start + batch_size]

        texts = []
        for query in batch:
            texts.append(query.getQuery())
        punt = model.CalculateScores(texts)

        if not isinstance(punt, np.ndarray): #DPR
            punt = punt.detach().cpu().numpy()
        order = np.argsort(-punt, axis=1, kind="stable")
        top = order[:, :k]

        for i in range(len(batch)):
            ids = []
            r = []
            for j in top[i]:
                doc_id = docs[j].GetId()
                ids.append(doc_id)
                r.append(doc_id in batch[i].relevant_document_ids)
            ids_retriv.append(ids)
            rel.append(r)

    return ids_retriv, rel

def retrieveQueryAndGetRelevancies(model: Retriever, q: list[Query], k: int):
    res = retrieveTopK(model, q, k)
    rel = res[1]
    return rel
