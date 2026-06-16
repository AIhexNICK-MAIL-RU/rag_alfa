"""Стадия 1 экстрактивного ответчика: собрать предложения-кандидаты из ВСЕХ
reranked-фрагментов и закодировать e5 ОДИН раз. Результат кэшируется, чтобы
подбор параметров сборки (ext_assemble.py) был мгновенным.

  python ext_encode.py
-> cache/ext_sent.pkl  (метаданные предложений)
   cache/ext_svec.npy  (эмбеддинги предложений)
   cache/ext_qvec.npy  (эмбеддинги вопросов)
"""
from __future__ import annotations
import os, re, pickle
import numpy as np
import pandas as pd
from rag_pipeline import Config

HERE = os.path.dirname(os.path.abspath(__file__))
E5_LOCAL = os.path.join(HERE, "models", "e5-base")
_SENT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


def sentences(text: str) -> list[str]:
    out = []
    for s in _SENT_RE.split(text):
        s = s.strip()
        if 12 <= len(s) <= 400:
            out.append(s)
    return out


def main():
    cfg = Config()
    q = pd.read_csv(cfg.questions_csv)
    q["query"] = q["query"].fillna("").astype(str)
    qids = q["q_id"].astype(int).tolist()
    qtexts = q["query"].tolist()

    with open(os.path.join(cfg.cache_dir, "retrieval_6977.pkl"), "rb") as f:
        R = pickle.load(f)

    cand_text, cand_q, cand_rank = [], [], []
    per_q_top = {}   # qid -> top_score
    for i, qid in enumerate(qids):
        r = R.get(qid)
        per_q_top[qid] = float(r["top_score"]) if r else -1e9
        if not r or not r["passages"]:
            continue
        seen = set()
        for prank, p in enumerate(r["passages"][:3]):
            cnt = 0
            for s in sentences(p):
                sig = s[:60].lower()
                if sig in seen:
                    continue
                seen.add(sig)
                cand_text.append(s); cand_q.append(i); cand_rank.append(prank)
                cnt += 1
                if cnt >= 8:   # не больше 8 предложений с одного фрагмента
                    break

    print(f"[enc] вопросов={len(qids)} предложений={len(cand_text)}", flush=True)

    from sentence_transformers import SentenceTransformer
    path = E5_LOCAL if os.path.isdir(E5_LOCAL) else cfg.embed_model
    e5 = SentenceTransformer(path, device=cfg.device)

    def enc(texts):
        return e5.encode([f"query: {t}" for t in texts], batch_size=256,
                         convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=True).astype(np.float32)

    qvec = enc(qtexts)
    print("[enc] кодирую предложения...", flush=True)
    svec = enc(cand_text)

    np.save(os.path.join(cfg.cache_dir, "ext_qvec.npy"), qvec)
    np.save(os.path.join(cfg.cache_dir, "ext_svec.npy"), svec)
    with open(os.path.join(cfg.cache_dir, "ext_sent.pkl"), "wb") as f:
        pickle.dump({"qids": qids, "qtexts": qtexts, "cand_text": cand_text,
                     "cand_q": np.array(cand_q, np.int32),
                     "cand_rank": np.array(cand_rank, np.int8),
                     "top": per_q_top}, f)
    print("[enc] готово -> cache/ext_*.{npy,pkl}")


if __name__ == "__main__":
    main()
