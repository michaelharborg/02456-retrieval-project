import contextlib
import os

import torch
import torch.nn.functional as F

from src.retrievers.base_retriever import Retriever
from src.retrievers.cache import cache_path, file_identity, fingerprint, load_pickle, save_pickle
from src.training.build import load_towers


def encode_texts(encoder, tokenizer, texts, max_len, batch_size, device):
    """Embed texts in batches of similar length (less padding), in input order.

    On CUDA the forward runs under bf16 autocast; vectors are returned as float32.
    """
    input_ids = tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]
    order = sorted(range(len(texts)), key=lambda i: len(input_ids[i]))
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if str(device).startswith("cuda")
                else contextlib.nullcontext())
    embeddings = [None] * len(texts)
    with torch.no_grad(), autocast:
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = tokenizer.pad({"input_ids": [input_ids[i] for i in rows]}, padding="longest", return_tensors="pt")
            output = encoder(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            for row, vector in zip(rows, F.normalize(output.float(), dim=-1)):
                embeddings[row] = vector
    return torch.stack(embeddings)


class DPR(Retriever):
    def __init__(self, documents, query_encoder, document_encoder, tokenizer,
                 query_max_len=64, passage_max_len=256, batch_size=128, device="cpu",
                 cache_dir=None, model_id=None):
        """With `cache_dir` and `model_id` (anything that changes when the weights change), the passage
        embeddings are saved on the first run and reloaded afterwards instead of re-encoding the corpus."""
        super().__init__(documents)
        self.query_encoder = query_encoder.to(device).eval()
        self.document_encoder = document_encoder.to(device).eval()
        self.tokenizer = tokenizer
        self.query_max_len = query_max_len
        self.batch_size = batch_size
        self.device = device

        documents_list = self.index.GetDocuments()
        path = None
        if cache_dir is not None and model_id is not None:
            path = cache_path(cache_dir, "dpr", fingerprint(documents_list, model_id, passage_max_len))
        cached = load_pickle(path) if path else None
        if cached is not None and len(cached) == len(documents_list):
            self.document_embeddings = cached.to(device)
            return
        texts = [document.GetText() for document in documents_list]
        self.document_embeddings = encode_texts(self.document_encoder, tokenizer, texts,
                                                passage_max_len, batch_size, device)
        if path:
            save_pickle(path, self.document_embeddings.cpu())

    @classmethod
    def from_checkpoint(cls, documents, checkpoint_dir, batch_size=128, device="cpu", cache_dir=None):
        query_encoder, document_encoder, meta, tokenizer = load_towers(checkpoint_dir, device)
        weights = ["query_encoder.pt", "document_encoder.pt"]
        model_id = [file_identity(os.path.join(checkpoint_dir, name)) for name in weights
                    if os.path.exists(os.path.join(checkpoint_dir, name))]
        return cls(documents, query_encoder, document_encoder, tokenizer,
                   meta["query_max_len"], meta["passage_max_len"], batch_size, device,
                   cache_dir=cache_dir, model_id=model_id)

    def CalculateScores(self, queries: list[str]):
        query_embeddings = encode_texts(self.query_encoder, self.tokenizer, queries,
                                        self.query_max_len, self.batch_size, self.device)
        return (query_embeddings @ self.document_embeddings.T).cpu().numpy()
