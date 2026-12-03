import os
import json
import numpy as np
from transformers import BertTokenizerFast
from src.data_utils.corpus import Corpus

DATASET = "fiqa"
MAX_TOKENS = 256 #as in DPR

c = Corpus(dataset_name=DATASET, base_dir="./retrieval_data")
stats = {"ds": DATASET}

all_passages = []
for split, ds in [("train", c.train), ("val", c.val), ("test", c.test)]:
    if ds is None:
        continue
    passages = [p for passage_list in ds["text"] for p in passage_list]       # Cada query té una llista de passatges, s'aplana
    all_passages += passages
    n_rel = np.array([len(c.relevant_ids[query_id]) for query_id in ds["query_id"]])

    stats[split] = {
        "num_queries": ds.num_rows,
        "num_passages": len(passages),
        "avg_query_words": float(np.mean([len(q.split()) for q in ds["question"]])),
        "avg_passage_words": float(np.mean([len(p.split()) for p in passages])),
        "avg_relevant": float(n_rel.mean()),
        "max_relevant": int(n_rel.max()),
        "more_than_1_relevant": 100 * float(np.mean(n_rel > 1)),
    }
    s = stats[split]
    print()
    print(f"Split {split}:")
    print(f"  {s['num_queries']} queries and {s['num_passages']} relevant passages")
    print(f"  A query has {s['avg_query_words']:.1f} words on average, a passage {s['avg_passage_words']:.1f} words")
    print(f"  Each query has {s['avg_relevant']:.2f} relevant passages on average (maximum {s['max_relevant']})")
    print(f"  {s['more_than_1_relevant']:.1f}% of the queries have more than one relevant passage")

stats["n_docs"] = len(all_passages)
print()
print(f"The corpus (all splits together) has {stats['n_docs']} passages")

tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
token_lengths = np.array([len(ids) for ids in tokenizer(all_passages)["input_ids"]])
stats["avg_bert_tokens"] = float(token_lengths.mean())
stats["pct_truncated"] = 100 * float(np.mean(token_lengths > MAX_TOKENS))
print(f"A passage has {stats['avg_bert_tokens']:.1f} BERT tokens on average")
print(f"{stats['pct_truncated']:.1f}% of the passages are longer than {MAX_TOKENS} tokens, so the DPR only sees their beginning")
