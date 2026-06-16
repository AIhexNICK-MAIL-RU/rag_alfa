"""Полный прогон RAG-пайплайна по questions.csv -> submission.csv.

Стадии (с кэшированием, чтобы пережить прерывания):
  1. Индекс корпуса (чанки + e5-эмбеддинги + BM25)            -> cache/
  2. Retrieval + rerank для всех вопросов                      -> cache/retrieval.pkl
  3. Генерация ответов батчами с чекпойнтами                   -> submission.csv

Запуск:  python run_submission.py [--limit N] [--stage retrieval|generate|all]
"""

from __future__ import annotations

import os
import sys
import time
import pickle
import argparse

import numpy as np
import pandas as pd

from rag_pipeline import Config, Index, Reranker, DenseEncoder, tokenize, NO_ANSWER


def stage_retrieval(cfg: Config, index: Index, queries: pd.DataFrame) -> dict:
    """Для каждого вопроса: гибридный поиск -> rerank -> top-k фрагментов + скоры."""
    cache_path = os.path.join(cfg.cache_dir, f"retrieval_{len(queries)}.pkl")
    if os.path.exists(cache_path):
        print("[retrieval] загружаю из кэша")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print("[retrieval] кодирую запросы (e5)")
    enc = DenseEncoder(cfg)
    q_emb = enc.encode(queries["query"].tolist(), prefix="query: ")
    del enc

    print("[retrieval] гибридный поиск (dense + BM25 + RRF)")
    cand_idx: list[list[int]] = []
    t0 = time.time()
    for i, q in enumerate(queries["query"].tolist()):
        toks = tokenize(q)
        cand_idx.append(index.fuse(q_emb[i], toks))
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(queries)}  ({time.time()-t0:.0f}s)")

    print("[retrieval] reranking (bge-reranker-v2-m3)")
    reranker = Reranker(cfg)
    chunk_texts = index.chunks["text"].tolist()
    chunk_web = index.chunks["web_id"].tolist()
    chunk_url = index.chunks["url"].tolist()

    results = {}
    t0 = time.time()
    for i, qid in enumerate(queries["q_id"].tolist()):
        cands = cand_idx[i]
        passages = [chunk_texts[j] for j in cands]
        scores = reranker.rank(queries["query"].iloc[i], passages)
        order = np.argsort(-scores)
        top = order[: cfg.rerank_topk]
        results[int(qid)] = {
            "passages": [passages[j] for j in top],
            "scores": [float(scores[j]) for j in top],
            "web_ids": [chunk_web[cands[j]] for j in top],
            "urls": [chunk_url[cands[j]] for j in top],
            "top_score": float(scores[top[0]]) if len(top) else -1e9,
        }
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(queries)}  ({time.time()-t0:.0f}s)")

    with open(cache_path, "wb") as f:
        pickle.dump(results, f)
    print("[retrieval] готово, сохранено в кэш")
    return results


def calibrate_threshold(results: dict, target_abstain: float = 0.0) -> float:
    """Печатает распределение top-скоров. Возвращает порог-перцентиль при необходимости."""
    scores = np.array([r["top_score"] for r in results.values()])
    qs = [5, 10, 25, 50, 75, 90]
    print("[calib] перцентили top_score:",
          {q: round(float(np.percentile(scores, q)), 3) for q in qs})
    if target_abstain > 0:
        return float(np.percentile(scores, target_abstain * 100))
    return None


def stage_generate(cfg: Config, queries: pd.DataFrame, results: dict):
    """Генерация ответов батчами с чекпойнтом в submission.csv."""
    from generator import Generator

    # восстановление по чекпойнту
    done: dict[int, str] = {}
    if os.path.exists(cfg.out_csv):
        prev = pd.read_csv(cfg.out_csv)
        done = dict(zip(prev["q_id"].astype(int), prev["answer_new"].astype(str)))
        print(f"[generate] найден чекпойнт: {len(done)} ответов")

    qmap = dict(zip(queries["q_id"].astype(int), queries["query"]))
    todo = [qid for qid in queries["q_id"].astype(int) if qid not in done]
    print(f"[generate] осталось сгенерировать: {len(todo)}")

    gen = Generator(cfg)

    def flush():
        rows = [{"q_id": qid, "answer_new": done[qid]} for qid in queries["q_id"].astype(int) if qid in done]
        pd.DataFrame(rows).to_csv(cfg.out_csv, index=False)

    batch: list[tuple[int, str, list[str]]] = []
    t0 = time.time()
    processed = 0

    def run_batch():
        nonlocal processed
        if not batch:
            return
        items = [(q, ps) for _, q, ps in batch]
        answers = gen.generate_batch(items)
        for (qid, _, _), ans in zip(batch, answers):
            done[qid] = ans
        processed += len(batch)
        batch.clear()

    for qid in todo:
        r = results.get(qid)
        query = qmap[qid]
        # абстиненция при слабой поддержке retrieval
        if r is None or not r["passages"] or r["top_score"] < cfg.abstain_threshold:
            done[qid] = NO_ANSWER
            continue
        batch.append((qid, query, r["passages"]))
        if len(batch) >= cfg.gen_batch_size:
            run_batch()
            # чекпойнт после каждого батча — переживаем ребут с потерей <= одного батча
            flush()
            if processed % (cfg.gen_batch_size * 10) == 0:
                rate = processed / max(1e-6, time.time() - t0)
                print(f"  сгенерировано {processed}/{len(todo)} "
                      f"({rate:.1f} q/s, ост. ~{(len(todo)-processed)/max(rate,1e-6)/60:.0f} мин)", flush=True)
    run_batch()
    flush()
    print(f"[generate] готово -> {cfg.out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="ограничить число вопросов (для отладки)")
    ap.add_argument("--stage", choices=["retrieval", "generate", "all"], default="all")
    ap.add_argument("--abstain", type=float, default=None, help="порог абстиненции (top_score)")
    args = ap.parse_args()

    cfg = Config()
    if args.abstain is not None:
        cfg.abstain_threshold = args.abstain
    print(f"[cfg] device={cfg.device} gen={cfg.gen_model}")

    queries = pd.read_csv(cfg.questions_csv)
    queries["query"] = queries["query"].fillna("").astype(str)
    if args.limit:
        queries = queries.head(args.limit).copy()
        cfg.out_csv = "submission_demo.csv"

    index = Index(cfg).build()
    results = stage_retrieval(cfg, index, queries)
    calibrate_threshold(results)

    if args.stage in ("generate", "all"):
        stage_generate(cfg, queries, results)


if __name__ == "__main__":
    main()
