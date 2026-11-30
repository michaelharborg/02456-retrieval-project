"""Write a self-contained HTML page for exploring attention in a trained encoder.

    python scripts/visualize_attention.py                       # a random test question and its first gold passage
    python scripts/visualize_attention.py --index 495           # a specific test question
    python scripts/visualize_attention.py --text "How do index funds work?" --text "An index fund tracks a market index."
    python scripts/visualize_attention.py --max-len 48 --out outputs/attention.html

Open the written file in a browser. The attention weights and the viewer are both inside that one file.
Each text is encoded on its own (a DPR tower never sees the question and the passage together), so the
page shows how tokens exchange information *within* one text. The weights come from an fp32 forward pass.
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEMPLATE = Path(__file__).with_name("attention_template.html")
QUANT = 65535  # weights are stored as little-endian uint16: round(weight * 65535)


def display_token(token: str) -> str:
    """Make byte-level BPE markers readable: a leading space instead of 'G-dot'."""
    return token.replace("\u0120", " ").replace("\u010a", "\u21b5")


def prepare(encoder) -> None:
    """Make an HF tower return attention weights (the fused attention kernels do not)."""
    if hasattr(encoder, "collect_attention"):
        encoder.model.set_attn_implementation("eager")
        encoder.collect_attention = True


def collect(encoder, tokenizer, text: str, max_len: int, device: str) -> dict:
    import torch

    enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    with torch.no_grad():
        encoder(enc["input_ids"], enc["attention_mask"])
    # one (1, heads, T, T) tensor per layer -> (layers, heads, T, T)
    attn = torch.stack([layer[0] for layer in encoder.attention_maps()]).float().cpu().numpy()
    ids = enc["input_ids"][0].tolist()
    special = set(tokenizer.all_special_ids)
    packed = (attn * QUANT).round().clip(0, QUANT).astype("<u2")
    return {
        "tokens": [display_token(token) for token in tokenizer.convert_ids_to_tokens(ids)],
        "special": [token_id in special for token_id in ids],
        "truncated": len(tokenizer(text)["input_ids"]) > len(ids),
        "attn": base64.b64encode(packed.tobytes()).decode("ascii"),
        "shape": list(attn.shape),
    }


def default_texts(args) -> list[tuple[str, str, str]]:
    """A test question and its first gold passage: (label, text, tower)."""
    from src.data_utils.corpus import Corpus

    corpus = Corpus(dataset_name=args.dataset, base_dir=f"{args.base_path}/retrieval_data")
    documents = corpus.all_documents
    passages = {doc_id[0]: text[0] for text, doc_id in zip(documents["text"], documents["document_id"])}
    queries = corpus.queries(args.split)
    position = args.index if args.index is not None else random.Random(args.seed).randrange(len(queries))
    query = queries[position]
    return [
        (f"{args.split} question #{position}", query.getQuery(), "query"),
        ("its first gold passage", passages[query.relevant_document_ids[0]], "document"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="out/full/hf_mean", help="DPR checkpoint folder")
    parser.add_argument("--text", action="append", help="text to inspect; repeat for several")
    parser.add_argument("--tower", default="document", choices=("query", "document"), help="tower used for --text")
    parser.add_argument("--dataset", default="fiqa", choices=("fiqa", "squad"))
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--base-path", default=".")
    parser.add_argument("--index", type=int, help="question position within the split (default: random)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-len", type=int, default=64, help="tokens kept per text; the page grows with its square")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="outputs/attention.html")
    parser.add_argument("--no-open", action="store_true", help="do not open the page in the browser")
    args = parser.parse_args()

    if not (Path(args.checkpoint) / "meta.json").exists():
        sys.exit(f"no checkpoint at {args.checkpoint}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from src.training.build import load_towers

    query_encoder, document_encoder, meta, tokenizer = load_towers(args.checkpoint, args.device)
    towers = {"query": query_encoder, "document": document_encoder}
    for encoder in {id(e): e for e in towers.values()}.values():
        prepare(encoder)

    if args.text:
        texts = [(f"text {i}", text, args.tower) for i, text in enumerate(args.text, 1)]
    else:
        texts = default_texts(args)

    entries = []
    for label, text, tower in texts:
        entry = collect(towers[tower], tokenizer, text, args.max_len, args.device)
        entry["label"] = label + (f" (first {args.max_len} tokens)" if entry.pop("truncated") else "")
        layers, heads, n_tokens, _ = entry.pop("shape")
        entries.append(entry)
        print(f"{label}: {n_tokens} tokens")

    data = {
        "model": meta.get("model_name", "custom encoder"),
        "pooling": meta.get("pooling_type", "cls"),
        "layers": layers,
        "heads": heads,
        "quant": QUANT,
        "texts": entries,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {layers} layers x {heads} heads)")
    if args.no_open:
        print(f"open in a browser: {out.resolve().as_uri()}")
    else:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
