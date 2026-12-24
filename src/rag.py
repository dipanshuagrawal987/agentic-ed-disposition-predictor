"""Product lookup (RAG): sentence-transformers embeddings + FAISS over the NEISS product list.
The Extractor names the products in words; we retrieve the top-5 codes per phrase and the LLM picks one."""
from functools import lru_cache

import faiss
import numpy as np

from src.config import EMBED_MODEL, MODELS
from src.llm import chat_json
from src.products import catalog
from src.schemas import ProductPick

INDEX_PATH = MODELS / "product_index.faiss"


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _index():
    cat = catalog()
    codes = np.array(sorted(cat), dtype=np.int64)
    titles = [cat[c] for c in codes]
    if INDEX_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        if index.ntotal == len(codes):
            return index, codes, titles
    emb = _encoder().encode(titles, normalize_embeddings=True, batch_size=128).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(INDEX_PATH))
    return index, codes, titles


def retrieve(phrases: list[str], k: int = 5) -> list[list[tuple[int, str]]]:
    if not phrases:
        return []
    index, codes, titles = _index()
    q = _encoder().encode(phrases, normalize_embeddings=True).astype("float32")
    _, idx = index.search(q, k)
    return [[(int(codes[i]), titles[i]) for i in row] for row in idx]


PICK_SYSTEM = (
    "You map phrases from an emergency-room injury report to NEISS consumer product codes. "
    "For each phrase you get up to 5 candidate codes. Choose the ONE candidate that best names the product "
    "or activity. If no candidate fits, return 0 for that phrase. Never invent a code that is not listed. "
    "Return JSON {\"codes\": [...]} with one code per phrase, same order."
)


def pick_products(narrative: str, phrases: list[str], case_id: str = "") -> tuple[list[int], list]:
    """Returns ([Product_1, Product_2, Product_3], candidates)."""
    phrases = phrases[:3]
    if not phrases:
        return [0, 0, 0], []
    cands = retrieve(phrases)
    lines = [f"Report: {narrative}", ""]
    for i, (ph, cs) in enumerate(zip(phrases, cands), 1):
        lines.append(f"Phrase {i}: \"{ph}\"")
        lines += [f"  {c}: {t}" for c, t in cs]
    parsed, _, _ = chat_json(PICK_SYSTEM, "\n".join(lines), ProductPick, case_id=case_id,
                             agent="product_picker", max_tokens=40)
    chosen = []
    for i, cs in enumerate(cands):
        allowed = {c for c, _ in cs}
        code = parsed.codes[i] if parsed and i < len(parsed.codes) else cs[0][0]
        chosen.append(code if (code in allowed or code == 0) else cs[0][0])
    # de-duplicate, keep order, drop zeros, pad to 3
    out = []
    for c in chosen:
        if c and c not in out:
            out.append(c)
    return (out + [0, 0, 0])[:3], cands
