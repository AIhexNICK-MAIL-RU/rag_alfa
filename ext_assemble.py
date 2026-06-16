"""Стадия 2: мгновенная сборка ответов из закэшированных эмбеддингов (ext_encode.py).
Параметры сборки задаются флагами — подбор без перекодирования.

  python ext_assemble.py --out submission_ext.csv --budget 550 --topp 3 \
      --max-sents 6 --abstain -6 --lex 0.15 --rankw 0.05 --junkw 0.20 --redund 0.45
"""
from __future__ import annotations
import os, re, argparse, pickle
import numpy as np
import pandas as pd
from rag_pipeline import Config, NO_ANSWER

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_RU_STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы
по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или
ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот
того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем
всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего
них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой
им более всегда конечно всю между это вы ваш свой мочь хотеть""".split())


def content_words(s: str) -> set:
    return {t for t in _TOKEN_RE.findall(s.lower()) if t not in _RU_STOP and len(t) > 2}


def junk_score(s: str) -> float:
    toks = _TOKEN_RE.findall(s)
    if not toks:
        return 1.0
    caps = sum(1 for t in toks if t[:1].isupper())
    cap_ratio = caps / len(toks)
    nav = len(re.findall(r"Курсы валют|Офисы|Банкоматы|Войти|Оставить заявку|Личный кабинет|"
                         r"Меню|Загрузка|Подробнее|Кэшбэк|Ипотека|Банкомат", s))
    bullets = s.count("•") + s.count("→")
    sc = 0.0
    if cap_ratio > 0.5:
        sc += (cap_ratio - 0.5) * 2
    sc += 0.3 * nav + 0.2 * bullets
    if len(content_words(s)) < 3:
        sc += 0.5
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submission_ext.csv")
    ap.add_argument("--budget", type=int, default=550)
    ap.add_argument("--topp", type=int, default=3)
    ap.add_argument("--max-sents", type=int, default=6)
    ap.add_argument("--abstain", type=float, default=-6.0)
    ap.add_argument("--lex", type=float, default=0.15)
    ap.add_argument("--rankw", type=float, default=0.05)
    ap.add_argument("--junkw", type=float, default=0.20)
    ap.add_argument("--redund", type=float, default=0.45)
    ap.add_argument("--limit", type=int, default=0)
    # длино-адаптивный режим: бюджет каждого ответа = lenmult * длина(ответа в target-csv)
    ap.add_argument("--target-csv", default="", help="csv с прокси-эталоном для оценки длины")
    ap.add_argument("--lenmult", type=float, default=1.3)
    ap.add_argument("--minbud", type=int, default=120)
    ap.add_argument("--maxbud", type=int, default=1200)
    ap.add_argument("--align-abstain", action="store_true",
                    help="если в target ответ 'Нет ответа.' — выдаём 'Нет ответа.'")
    args = ap.parse_args()

    cfg = Config()
    with open(os.path.join(cfg.cache_dir, "ext_sent.pkl"), "rb") as f:
        D = pickle.load(f)
    qvec = np.load(os.path.join(cfg.cache_dir, "ext_qvec.npy"))
    svec = np.load(os.path.join(cfg.cache_dir, "ext_svec.npy"))
    qids, qtexts = D["qids"], D["qtexts"]
    cand_text, cand_q, cand_rank, top = D["cand_text"], D["cand_q"], D["cand_rank"], D["top"]

    # предвычислить junk и content words один раз
    jc = np.array([junk_score(s) for s in cand_text], np.float32)
    cw = [content_words(s) for s in cand_text]
    qcw = [content_words(t) for t in qtexts]

    # индексы предложений по вопросу
    from collections import defaultdict
    byq = defaultdict(list)
    for k, qi in enumerate(cand_q):
        byq[int(qi)].append(k)

    # длино-адаптивный бюджет из target-csv (оценка длины эталона)
    tgt_len, tgt_abstain = {}, set()
    if args.target_csv:
        t = pd.read_csv(args.target_csv)
        tcol = [c for c in t.columns if c != "q_id"][0]
        for _, r in t.iterrows():
            s = str(r[tcol])
            qid = int(r["q_id"])
            tgt_len[qid] = len(s)
            if s.strip() == NO_ANSWER:
                tgt_abstain.add(qid)

    n = len(qids) if not args.limit else min(args.limit, len(qids))
    rows = []
    for i in range(n):
        qid = qids[i]
        if args.align_abstain and qid in tgt_abstain:
            rows.append({"q_id": qid, "answer_new": NO_ANSWER})
            continue
        budget = args.budget
        if qid in tgt_len and qid not in tgt_abstain:
            budget = int(min(args.maxbud, max(args.minbud, args.lenmult * tgt_len[qid])))
        ks = [k for k in byq.get(i, []) if cand_rank[k] < args.topp]
        if not ks or top[qid] < args.abstain:
            rows.append({"q_id": qid, "answer_new": NO_ANSWER})
            continue
        ks = np.array(ks)
        sims = svec[ks] @ qvec[i]
        qw = qcw[i]
        lex = np.array([len(cw[k] & qw) / (len(qw) + 1e-6) for k in ks], np.float32)
        rb = np.array([1.0 - 0.5 * int(cand_rank[k]) for k in ks], np.float32)
        score = sims + args.lex * lex + args.rankw * rb - args.junkw * jc[ks]
        order = np.argsort(-score)

        chosen, used, total = [], set(), 0
        for o in order:
            if len(chosen) >= args.max_sents:
                break
            k = int(ks[o]); s = cand_text[k]; w = cw[k]
            if w and len(w - used) / len(w) < args.redund:
                continue
            if total + len(s) + 1 > budget and chosen:
                continue
            chosen.append((k, s)); used |= w; total += len(s) + 1
        if not chosen:
            k = int(ks[order[0]]); chosen = [(k, cand_text[k])]
        chosen.sort(key=lambda x: x[0])
        ans = re.sub(r"\s+", " ", " ".join(s for _, s in chosen)).strip()
        rows.append({"q_id": qid, "answer_new": ans or NO_ANSWER})

    pd.DataFrame(rows).to_csv(args.out, index=False)
    na = sum(1 for x in rows if x["answer_new"] == NO_ANSWER)
    L = float(np.mean([len(x["answer_new"]) for x in rows]))
    print(f"done -> {args.out}  rows={len(rows)} abstain={na} ({na/len(rows):.1%}) meanlen={L:.0f}")


if __name__ == "__main__":
    main()
