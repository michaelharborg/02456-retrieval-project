import os
import json
import time
import random
import torch
import numpy as np
import hydra
from omegaconf import OmegaConf
from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.bm25 import BM25
from src.retrievers.tf_idf import TFIDF
from src.retrievers.dpr import DPR
from src.retrievers.models.bert_encoder import BertEncoder
from src.retrievers.utils import retrieveTopK
from src.evaluation.metrics import evaluate_relevancies

SEED = 33 #same as used in train
KS = [1, 5, 10, 20, 50, 100]

def build_dpr(cfg, documents):
    encoder_type = cfg.model.get("encoder_type", "own")
    query_weights_path = cfg.model.get("query_encoder_weights_path", None)
    document_weights_path = cfg.model.get("document_encoder_weights_path", None)

    if encoder_type != "bert":
        model = DPR(cfg, documents)
    else:

        dpr_cfg = OmegaConf.create(OmegaConf.to_container(cfg))
        dpr_cfg.model.pop("query_encoder_weights_path", None)
        dpr_cfg.model.pop("document_encoder_weights_path", None)
        model = DPR(dpr_cfg, documents)

        model.query_encoder = BertEncoder(cfg.model.pooling_type).to(model.device)
        model.document_encoder = BertEncoder(cfg.model.pooling_type).to(model.device)
        if query_weights_path:
            model.query_encoder.load_state_dict(torch.load(query_weights_path, map_location=model.device))
        if document_weights_path:
            model.document_encoder.load_state_dict(torch.load(document_weights_path, map_location=model.device))

    model.EncodeDocuments()
    name = f"dpr_{encoder_type}_{cfg.model.pooling_type}"
    if query_weights_path is None:
        name += "_untrained"
    return model, name

def build_retriever(cfg, documents):
    method = cfg.retriever.method
    if method == "bm25":
        model = BM25(documents=documents, k1=cfg.retriever.k1, b=cfg.retriever.b)
        name = f"bm25_k1{cfg.retriever.k1}_b{cfg.retriever.b}"
    elif method == "tf-idf":
        model = TFIDF(documents=documents)
        name = "tf-idf"
    elif method == "dpr":
        model, name = build_dpr(cfg, documents)
    else:
        raise ValueError(f"Unknown retrieval method: {method}")
    return model, name

def get_queries(c, split: str):
    dataset = {"train": c.train, "val": c.val, "test": c.test}[split]
    if dataset is None:
        return None
    queries = []
    for i in range(dataset.num_rows):
        query_id = dataset["query_id"][i]
        queries.append(Query(dataset["question"][i], id=query_id, relevant_document_ids=c.relevant_ids[query_id]))
    return queries

@hydra.main(config_path="config", config_name="fiqa_experiment.yaml", version_base=None)
def main(cfg):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    c = Corpus(dataset_name=cfg.dataset.name, base_dir=f"{cfg.base_path}/retrieval_data")
    ds_name = cfg.dataset.name

    t_ini = time.time()
    model, name = build_retriever(cfg, c.all_documents)
    name = cfg.get("run_name", name)
    t_fi = time.time()
    index_time = t_fi - t_ini
    n_docs = len(model.index.GetDocuments())
    print()
    print(f"Model: {name}")
    print(f"Built the index over {n_docs} documents in {index_time:.1f} seconds")

    os.makedirs("results/runs", exist_ok=True)

    for split in ["val", "test"]:
        queries = get_queries(c, split)
        if queries is None:
            continue

        t_ini = time.time()
        ids_retriv, rel = retrieveTopK(model, queries, k=max(KS))
        t_fi = time.time()
        search_time = t_fi- t_ini

        n_relevant = [query.getNumberOfRelevantDocuments() for query in queries]
        scores = evaluate_relevancies(rel, n_relevant, KS)
        print()
        print(f"Results on {split} ({scores['num_queries']} queries, search took {search_time:.1f} seconds):")
        print(f"P@1= {scores['P@1']:.3f} the first result is correct for {100 * scores['P@1']:.1f}% of the queries")
        print(f"R@10= {scores['R@10']:.3f}{100 * scores['R@10']:.1f}% of the correct passages are in the top 10")
        print(f"R@100= {scores['R@100']:.3f}{100 * scores['R@100']:.1f}% of the correct passages are in the top 100")
        print(f"Hit@10= {scores['Hit@10']:.3f} {100 * scores['Hit@10']:.1f}% of the queries have at least one correct passage in the top 10")
        print(f"MRR@10= {scores['MRR@10']:.3f} mean of 1/position of the first correct passage (0 if not in the top 10)")

        with open(f"results/runs/{ds_name}_{split}_{name}.json", "w") as f:
            json.dump({query.id: ids for query, ids in zip(queries, ids_retriv)}, f)

        result = {
            "dataset": ds_name,
            "split": split,
            "method": name,
            "metrics": scores,
            "n_docs": n_docs,
            "index_time": index_time,
            "search_time": search_time,
            "seed": SEED,
            "config": OmegaConf.to_container(cfg),
        }
        with open(f"results/{ds_name}_{split}_{name}.json", "w") as f:
            json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()
