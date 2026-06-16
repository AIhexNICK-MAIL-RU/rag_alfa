"""Запуск полного пайплайна на ЛОКАЛЬНО скачанных моделях (models/…).
Если локальной папки нет — откатывается на HF-идентификатор из Config.

Отличие от run_submission: retrieval+rerank сделан ВОЗОБНОВЛЯЕМЫМ
(инкрементальные чекпойнты), чтобы ребут/сон не теряли прогресс.
"""
import os
import time
import pickle

import numpy as np
import pandas as pd

from rag_pipeline import Config, Index, Reranker, DenseEncoder, tokenize
import run_submission as rs

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = {
    "embed_model": "models/e5-base",
    "rerank_model": "models/bge-reranker-v2-m3",
    "gen_model": "models/qwen2.5-3b-instruct",
}


def resumable_retrieval(cfg: Config, index: Index, queries: pd.DataFrame) -> dict:
    """Гибридный поиск -> rerank с инкрементальными чекпойнтами.

    Кэш кандидатов (q_emb+RRF) -> cache/cand_{N}.pkl (чтобы ребут не пересчитывал поиск).
    Готовые результаты реранка -> cache/rerank_partial_{N}.pkl (чекпойнт каждые 100).
    Финальный полный словарь -> cache/retrieval_{N}.pkl (как в run_submission).
    """
    n = len(queries)
    final_path = os.path.join(cfg.cache_dir, f"retrieval_{n}.pkl")
    if os.path.exists(final_path):
        print("[retrieval] загружаю из кэша (готово)")
        with open(final_path, "rb") as f:
            return pickle.load(f)

    cand_path = os.path.join(cfg.cache_dir, f"cand_{n}.pkl")
    if os.path.exists(cand_path):
        print("[retrieval] кандидаты из кэша")
        with open(cand_path, "rb") as f:
            cand_idx = pickle.load(f)
    else:
        print("[retrieval] кодирую запросы (e5)")
        enc = DenseEncoder(cfg)
        q_emb = enc.encode(queries["query"].tolist(), prefix="query: ")
        del enc
        print("[retrieval] гибридный поиск (dense + BM25 + RRF)")
        cand_idx = []
        t0 = time.time()
        for i, q in enumerate(queries["query"].tolist()):
            cand_idx.append(index.fuse(q_emb[i], tokenize(q)))
            if (i + 1) % 1000 == 0:
                print(f"  поиск {i+1}/{n}  ({time.time()-t0:.0f}s)", flush=True)
        with open(cand_path, "wb") as f:
            pickle.dump(cand_idx, f)

    # --- возобновляемый реранк ---
    partial_path = os.path.join(cfg.cache_dir, f"rerank_partial_{n}.pkl")
    results: dict = {}
    if os.path.exists(partial_path):
        with open(partial_path, "rb") as f:
            results = pickle.load(f)
        print(f"[rerank] чекпойнт: уже готово {len(results)}/{n}")

    chunk_texts = index.chunks["text"].tolist()
    chunk_web = index.chunks["web_id"].tolist()
    chunk_url = index.chunks["url"].tolist()
    qids = queries["q_id"].astype(int).tolist()
    qtexts = queries["query"].tolist()

    todo = [i for i, qid in enumerate(qids) if int(qid) not in results]
    if not todo:
        print("[rerank] всё готово, сохраняю финал")
        with open(final_path, "wb") as f:
            pickle.dump(results, f)
        return results

    print(f"[retrieval] reranking (bge-reranker-v2-m3) — осталось {len(todo)}/{n}")
    reranker = Reranker(cfg)
    t0 = time.time()
    since_ckpt = 0
    for c, i in enumerate(todo):
        cands = cand_idx[i]
        passages = [chunk_texts[j] for j in cands]
        scores = reranker.rank(qtexts[i], passages)
        order = np.argsort(-scores)[: cfg.rerank_topk]
        results[int(qids[i])] = {
            "passages": [passages[j] for j in order],
            "scores": [float(scores[j]) for j in order],
            "web_ids": [chunk_web[cands[j]] for j in order],
            "urls": [chunk_url[cands[j]] for j in order],
            "top_score": float(scores[order[0]]) if len(order) else -1e9,
        }
        since_ckpt += 1
        if (c + 1) % 100 == 0:
            with open(partial_path, "wb") as f:
                pickle.dump(results, f)
            since_ckpt = 0
            rate = (c + 1) / max(1e-6, time.time() - t0)
            eta = (len(todo) - c - 1) / max(rate, 1e-6) / 60
            print(f"  реранк {len(results)}/{n}  ({rate:.1f} q/s, ост. ~{eta:.0f} мин)", flush=True)

    with open(partial_path, "wb") as f:
        pickle.dump(results, f)
    with open(final_path, "wb") as f:
        pickle.dump(results, f)
    print("[retrieval] reranking готов, сохранён финал")
    return results


def main():
    cfg = Config()
    for attr, rel in LOCAL.items():
        p = os.path.join(HERE, rel)
        if os.path.isdir(p) and os.listdir(p):
            setattr(cfg, attr, p)
    # профиль генерации можно переопределить через env (быстрый 0.5B / качественный 3B)
    if os.environ.get("GEN_MODEL"):
        cfg.gen_model = os.environ["GEN_MODEL"]
    if os.environ.get("MAX_NEW_TOKENS"):
        cfg.max_new_tokens = int(os.environ["MAX_NEW_TOKENS"])
    print(f"[cfg] device={cfg.device} max_new_tokens={cfg.max_new_tokens}")
    print(f"[cfg] embed={cfg.embed_model}\n[cfg] rerank={cfg.rerank_model}\n[cfg] gen={cfg.gen_model}")

    queries = pd.read_csv(cfg.questions_csv)
    queries["query"] = queries["query"].fillna("").astype(str)

    index = Index(cfg).build()
    results = resumable_retrieval(cfg, index, queries)
    rs.calibrate_threshold(results)
    rs.stage_generate(cfg, queries, results)
    print("DONE submission ->", cfg.out_csv)


if __name__ == "__main__":
    main()
