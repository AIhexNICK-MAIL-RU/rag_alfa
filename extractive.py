"""Экстрактивная генерация ответов из закэшированных reranked-фрагментов.

Не использует LLM. Для каждого вопроса выбирает наиболее релевантные предложения
из top-фрагментов: релевантность = e5-косинус(вопрос, предложение) + лексический
бонус за общие термины + бонус за ранг исходного фрагмента. Собирает связный ответ
в пределах бюджета символов. Метрика Recall-L основана на recall-компоненте
BERTScore — экстракция из источника сохраняет токены эталона и не галлюцинирует.

Все предложения всех вопросов кодируются e5 одним большим проходом (быстро на MPS).

  python extractive.py --out submission_ext.csv --budget 550 --topp 3 \
      --max-sents 6 --abstain -6 [--limit N]
"""
from __future__ import annotations

import os
import re
import argparse
import pickle

import numpy as np
import pandas as pd

from rag_pipeline import Config, NO_ANSWER

HERE = os.path.dirname(os.path.abspath(__file__))
E5_LOCAL = os.path.join(HERE, "models", "e5-base")

_SENT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_RU_STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы
по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или
ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот
того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем
всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего
них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой
им более всегда конечно всю между это вы ваш свой мочь хотеть""".split())


def sentences(text: str) -> list[str]:
    out = []
    for s in _SENT_RE.split(text):
        s = s.strip()
        if len(s) < 12 or len(s) > 400:
            continue
        out.append(s)
    return out


def content_words(s: str) -> set:
    return {t for t in _TOKEN_RE.findall(s.lower()) if t not in _RU_STOP and len(t) > 2}


def junk_score(s: str) -> float:
    """Чем выше — тем больше похоже на навигацию/мусор (не пригодно как ответ)."""
    toks = _TOKEN_RE.findall(s)
    if not toks:
        return 1.0
    # доля «титульных» слов (с заглавной) — у меню/списков услуг высокая
    caps = sum(1 for t in toks if t[:1].isupper())
    cap_ratio = caps / len(toks)
    # наличие глобальной навигации
    nav = len(re.findall(r"Курсы валют|Офисы|Банкоматы|Войти|Оставить заявку|"
                         r"Личный кабинет|Меню|Загрузка|Подробнее|Кэшбэк|Карты|"
                         r"Кредиты|Вклады|Ипотека", s))
    bullets = s.count("•") + s.count("→")
    score = 0.0
    if cap_ratio > 0.5:
        score += (cap_ratio - 0.5) * 2
    score += 0.3 * nav
    score += 0.2 * bullets
    # очень мало содержательных слов
    if len(content_words(s)) < 3:
        score += 0.5
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submission_ext.csv")
    ap.add_argument("--budget", type=int, default=550)
    ap.add_argument("--topp", type=int, default=3)
    ap.add_argument("--max-sents", type=int, default=6)
    ap.add_argument("--abstain", type=float, default=-6.0)
    ap.add_argument("--lex", type=float, default=0.15, help="вес лексического бонуса")
    ap.add_argument("--rankw", type=float, default=0.05, help="бонус за ранг фрагмента")
    ap.add_argument("--junkw", type=float, default=0.20, help="штраф за мусорность")
    ap.add_argument("--redund", type=float, default=0.45, help="порог новизны слов")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = Config()
    q = pd.read_csv(cfg.questions_csv)
    q["query"] = q["query"].fillna("").astype(str)
    if args.limit:
        q = q.head(args.limit).copy()
    qids = q["q_id"].astype(int).tolist()
    qtexts = q["query"].tolist()

    with open(os.path.join(cfg.cache_dir, "retrieval_6977.pkl"), "rb") as f:
        R = pickle.load(f)

    # --- собрать все предложения-кандидаты со ссылкой на вопрос ---
    cand_text: list[str] = []
    per_q: list[list[int]] = []   # индексы в cand_text для каждого вопроса
    per_q_rank: list[list[int]] = []  # ранг исходного фрагмента (0=top)
    for i, qid in enumerate(qids):
        r = R.get(qid)
        idxs, ranks = [], []
        if r and r["passages"] and r["top_score"] >= args.abstain:
            seen = set()
            for prank, p in enumerate(r["passages"][:args.topp]):
                for s in sentences(p):
                    sig = s[:60].lower()
                    if sig in seen:
                        continue
                    seen.add(sig)
                    idxs.append(len(cand_text))
                    cand_text.append(s)
                    ranks.append(prank)
        per_q.append(idxs)
        per_q_rank.append(ranks)

    print(f"[ext] вопросов={len(qids)}  кандидатов-предложений={len(cand_text)}", flush=True)

    # --- e5: один большой проход ---
    from sentence_transformers import SentenceTransformer
    path = E5_LOCAL if os.path.isdir(E5_LOCAL) else cfg.embed_model
    e5 = SentenceTransformer(path, device=cfg.device)

    def enc(texts):
        return e5.encode([f"query: {t}" for t in texts], batch_size=256,
                         convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=True).astype(np.float32)

    qvecs = enc(qtexts)
    print("[ext] кодирую предложения...", flush=True)
    svecs = enc(cand_text) if cand_text else np.zeros((0, qvecs.shape[1]), np.float32)

    junk = np.array([junk_score(s) for s in cand_text], np.float32) if cand_text else np.zeros(0)
    cand_cw = [content_words(s) for s in cand_text]
    qcw = [content_words(t) for t in qtexts]

    rows = []
    for i, qid in enumerate(qids):
        idxs = per_q[i]
        if not idxs:
            rows.append({"q_id": qid, "answer_new": NO_ANSWER})
            continue
        idxs = np.array(idxs)
        sims = svecs[idxs] @ qvecs[i]
        qw = qcw[i]
        lex = np.array([len(cand_cw[j] & qw) / (len(qw) + 1e-6) for j in idxs], np.float32)
        rankbonus = np.array([1.0 - 0.5 * per_q_rank[i][k] for k in range(len(idxs))], np.float32)
        score = sims + args.lex * lex + args.rankw * rankbonus - args.junkw * junk[idxs]
        order = np.argsort(-score)

        chosen, used, total = [], set(), 0
        for k in order:
            if len(chosen) >= args.max_sents:
                break
            j = int(idxs[k])
            s = cand_text[j]
            w = cand_cw[j]
            if w and len(w - used) / len(w) < args.redund:
                continue
            if total + len(s) + 1 > args.budget and chosen:
                continue
            chosen.append((j, s))
            used |= w
            total += len(s) + 1
        if not chosen:
            j = int(idxs[order[0]])
            chosen = [(j, cand_text[j])]
        chosen.sort(key=lambda x: x[0])  # читаемый порядок (по исходному появлению)
        ans = re.sub(r"\s+", " ", " ".join(s for _, s in chosen)).strip()
        rows.append({"q_id": qid, "answer_new": ans or NO_ANSWER})

    pd.DataFrame(rows).to_csv(args.out, index=False)
    na = sum(1 for x in rows if x["answer_new"] == NO_ANSWER)
    L = np.mean([len(x["answer_new"]) for x in rows])
    print(f"done -> {args.out}  abstain={na} ({na/len(rows):.1%})  meanlen={L:.0f}")


if __name__ == "__main__":
    main()
