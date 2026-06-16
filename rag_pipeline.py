"""
RAG-пайплайн для задачи «RAG-ответы по базе знаний» (Альфа-Банк x МФТИ).

Архитектура: retrieval (hybrid: dense e5 + BM25, слияние через RRF)
             -> reranking (cross-encoder bge-reranker-v2-m3)
             -> grounding (сборка контекста из top-k фрагментов)
             -> generation (локальная LLM Qwen2.5-Instruct, ответ строго по контексту)

Всё работает локально (CPU/MPS/CUDA), только open-source модели, без внешних API.
"""

from __future__ import annotations

import os
import re
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

# ----------------------------------------------------------------------------
# Конфигурация
# ----------------------------------------------------------------------------


@dataclass
class Config:
    # данные
    questions_csv: str = "questions.csv"
    websites_csv: str = "websites.csv"
    out_csv: str = "submission.csv"
    cache_dir: str = "cache"

    # модели (все open-source, свободная лицензия)
    embed_model: str = "intfloat/multilingual-e5-base"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    gen_model: str = "Qwen/Qwen2.5-3B-Instruct"

    # чанкинг
    chunk_chars: int = 900       # целевой размер фрагмента в символах
    chunk_overlap: int = 200     # перекрытие между фрагментами
    min_chunk_chars: int = 60    # отбрасываем слишком короткие фрагменты

    # retrieval
    dense_topn: int = 60
    bm25_topn: int = 60
    rrf_k: int = 60              # константа сглаживания в Reciprocal Rank Fusion
    fused_topn: int = 30         # сколько кандидатов отдаём в reranker

    # rerank / grounding
    rerank_topk: int = 5         # сколько фрагментов идёт в контекст
    max_context_chars: int = 2400
    # порог абстиненции: если лучший скор reranker ниже — отвечаем «Нет ответа.»
    abstain_threshold: float = -2.0

    # generation
    max_new_tokens: int = 200
    gen_batch_size: int = 16

    device: str = field(default_factory=lambda: (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    ))


NO_ANSWER = "Нет ответа."

# ----------------------------------------------------------------------------
# Очистка текста и чанкинг
# ----------------------------------------------------------------------------

_WS_RE = re.compile(r"[ \t ]+")
_NL_RE = re.compile(r"\n{2,}")
# грубое деление на предложения (рус.): по .!?\n с сохранением границ
_SENT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


def clean_text(text: str) -> str:
    """Нормализуем пробелы/переводы строк, убираем markdown-разметку таблиц."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r", "\n")
    # markdown-таблицы -> убираем разделители-палочки, чтобы не зашумлять
    text = re.sub(r"\|\s*-+\s*", " ", text)
    text = text.replace("|", " ")
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text) if p and p.strip()]
    return parts


def chunk_document(title: str, text: str, cfg: Config) -> list[str]:
    """Бьём документ на фрагменты ~chunk_chars символов с перекрытием по предложениям.

    К каждому фрагменту добавляем заголовок страницы — это даёт контекст
    и улучшает и retrieval, и генерацию.
    """
    title = (title or "").strip()
    sents = split_sentences(text)
    if not sents:
        return []

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    i = 0
    while i < len(sents):
        s = sents[i]
        # очень длинное «предложение» — режем по символам жёстко
        if len(s) > cfg.chunk_chars and not cur:
            for j in range(0, len(s), cfg.chunk_chars):
                chunks.append(s[j:j + cfg.chunk_chars])
            i += 1
            continue
        if cur_len + len(s) + 1 > cfg.chunk_chars and cur:
            chunks.append(" ".join(cur))
            # перекрытие: оставляем хвост предложений на ~overlap символов
            ov: list[str] = []
            ov_len = 0
            for s_prev in reversed(cur):
                if ov_len + len(s_prev) > cfg.chunk_overlap:
                    break
                ov.insert(0, s_prev)
                ov_len += len(s_prev) + 1
            cur = ov
            cur_len = ov_len
        cur.append(s)
        cur_len += len(s) + 1
        i += 1
    if cur:
        chunks.append(" ".join(cur))

    out = []
    for c in chunks:
        c = c.strip()
        if len(c) < cfg.min_chunk_chars:
            continue
        out.append(f"{title}. {c}" if title else c)
    return out


def build_chunks(cfg: Config) -> pd.DataFrame:
    """Строим таблицу фрагментов из корпуса websites.csv."""
    w = pd.read_csv(cfg.websites_csv)
    rows = []
    for r in w.itertuples(index=False):
        text = clean_text(getattr(r, "text", ""))
        title = clean_text(getattr(r, "title", ""))
        if not text:
            continue
        for ci, ch in enumerate(chunk_document(title, text, cfg)):
            rows.append({
                "web_id": r.web_id,
                "url": r.url,
                "title": title,
                "chunk_id": f"{r.web_id}_{ci}",
                "text": ch,
            })
    chunks = pd.DataFrame(rows).reset_index(drop=True)
    return chunks


# ----------------------------------------------------------------------------
# BM25 (лексический retrieval)
# ----------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

_RU_STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы
по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или
ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот
того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем
всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего
них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой
им более всегда конечно всю между это вы ваш свой""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _RU_STOP and len(t) > 1]


# ----------------------------------------------------------------------------
# Dense-эмбеддинги (e5)
# ----------------------------------------------------------------------------


class DenseEncoder:
    def __init__(self, cfg: Config):
        from sentence_transformers import SentenceTransformer
        self.cfg = cfg
        self.model = SentenceTransformer(cfg.embed_model, device=cfg.device)

    def encode(self, texts: list[str], prefix: str, batch_size: int = 64) -> np.ndarray:
        # e5 требует префиксы "query: " / "passage: "
        texts = [f"{prefix}{t}" for t in texts]
        emb = self.model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=True,
        )
        return emb.astype(np.float32)


# ----------------------------------------------------------------------------
# Индекс: dense-матрица + BM25
# ----------------------------------------------------------------------------


class Index:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.chunks: pd.DataFrame | None = None
        self.emb: np.ndarray | None = None
        self.bm25 = None

    def build(self):
        from rank_bm25 import BM25Okapi
        cfg = self.cfg
        os.makedirs(cfg.cache_dir, exist_ok=True)
        chunks_path = os.path.join(cfg.cache_dir, "chunks.parquet")
        emb_path = os.path.join(cfg.cache_dir, "emb.npy")
        bm25_path = os.path.join(cfg.cache_dir, "bm25.pkl")

        if os.path.exists(chunks_path):
            print("[index] загружаю чанки из кэша")
            self.chunks = pd.read_parquet(chunks_path)
        else:
            print("[index] строю чанки из корпуса")
            self.chunks = build_chunks(cfg)
            self.chunks.to_parquet(chunks_path)
        print(f"[index] фрагментов: {len(self.chunks)}")

        if os.path.exists(emb_path):
            print("[index] загружаю эмбеддинги из кэша")
            self.emb = np.load(emb_path)
        else:
            print("[index] кодирую фрагменты (e5)")
            enc = DenseEncoder(cfg)
            self.emb = enc.encode(self.chunks["text"].tolist(), prefix="passage: ")
            np.save(emb_path, self.emb)
            del enc

        if os.path.exists(bm25_path):
            print("[index] загружаю BM25 из кэша")
            with open(bm25_path, "rb") as f:
                self.bm25 = pickle.load(f)
        else:
            print("[index] строю BM25")
            toks = [tokenize(t) for t in self.chunks["text"].tolist()]
            self.bm25 = BM25Okapi(toks)
            with open(bm25_path, "wb") as f:
                pickle.dump(self.bm25, f)
        return self

    def fuse(self, q_emb: np.ndarray, q_tokens: list[str]) -> list[int]:
        """Гибридный поиск: dense + BM25, слияние через Reciprocal Rank Fusion."""
        cfg = self.cfg
        # dense
        sims = self.emb @ q_emb  # эмбеддинги нормированы -> косинус
        dense_idx = np.argpartition(-sims, cfg.dense_topn)[:cfg.dense_topn]
        dense_idx = dense_idx[np.argsort(-sims[dense_idx])]
        # bm25
        bm_scores = self.bm25.get_scores(q_tokens)
        bm_idx = np.argpartition(-bm_scores, cfg.bm25_topn)[:cfg.bm25_topn]
        bm_idx = bm_idx[np.argsort(-bm_scores[bm_idx])]
        # RRF
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(dense_idx):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (cfg.rrf_k + rank + 1)
        for rank, idx in enumerate(bm_idx):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (cfg.rrf_k + rank + 1)
        fused = sorted(rrf.items(), key=lambda x: -x[1])[:cfg.fused_topn]
        return [int(i) for i, _ in fused]


# ----------------------------------------------------------------------------
# Reranker (cross-encoder)
# ----------------------------------------------------------------------------


class Reranker:
    def __init__(self, cfg: Config):
        from sentence_transformers import CrossEncoder
        self.cfg = cfg
        self.model = CrossEncoder(cfg.rerank_model, device=cfg.device, max_length=512)

    def rank(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.array([])
        pairs = [[query, p] for p in passages]
        scores = self.model.predict(
            pairs, batch_size=32, convert_to_numpy=True, show_progress_bar=False,
            activation_fn=torch.nn.Identity(),  # сырые логиты (для порога абстиненции)
        )
        return np.asarray(scores, dtype=np.float32)
