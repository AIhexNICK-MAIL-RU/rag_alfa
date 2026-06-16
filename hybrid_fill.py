"""Гибрид: сильная база (cap400) + заполнение УВЕРЕННЫХ абстиненций экстрактивным
контентом. База абстинирует 32%; для метрики (recall) заполнение помогает, если
эталон содержателен (recall ~0.7 вместо ~0.45 у «Нет ответа.»), но сильно вредит,
если эталон сам «Нет ответа.» (штраф за длину → 0). Поэтому заполняем только
вопросы с высоким top_score реранкера (вероятно отвечаемые), чистим контент.

  python hybrid_fill.py --base submission.csv --ext ext_fill.csv \
      --out submission_hybrid.csv --thr 0.0 --cap 400
"""
from __future__ import annotations
import re, argparse, pickle
import pandas as pd
from optimize_baseline import clean, trim_to, NO_ANSWER

# префиксы-имена файлов и явный мусор источника
_PDFPRE = re.compile(r"^\s*[A-Za-z0-9_\-]+\.(pdf|docx?|xlsx?|html?)\.?\s*", re.I)
_URLPRE = re.compile(r"^\s*https?://\S+\s*")
_TITLE_BLOG = re.compile(r"^[^.]{0,80}—\s*Блог\s*[^.]{0,40}\.\s*", re.I)


def clean_ext(text: str) -> str:
    t = text
    for _ in range(3):
        t2 = _PDFPRE.sub("", t)
        t2 = _URLPRE.sub("", t2)
        if t2 == t:
            break
        t = t2
    t = clean(t)
    # убрать «висячие» куски-заголовки страниц в начале ("Что такое X.")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="submission.csv")
    ap.add_argument("--ext", default="ext_fill.csv")
    ap.add_argument("--out", default="submission_hybrid.csv")
    ap.add_argument("--thr", type=float, default=0.0, help="мин. top_score для заполнения абстиненции")
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--min-len", type=int, default=40, help="мин. длина заполнения, иначе оставить абстиненцию")
    args = ap.parse_args()

    base = pd.read_csv(args.base)
    ext = pd.read_csv(args.ext).set_index("q_id")
    R = pickle.load(open("cache/retrieval_6977.pkl", "rb"))

    filled = 0
    rows = []
    for _, r in base.iterrows():
        qid = int(r["q_id"])
        ans = str(r["answer_new"])
        if ans.strip() == NO_ANSWER and qid in R and R[qid]["top_score"] >= args.thr:
            c = clean_ext(str(ext.loc[qid, "answer_new"])) if qid in ext.index else ""
            c = trim_to(c, args.cap) if c else ""
            if len(c) >= args.min_len:
                ans = c
                filled += 1
        rows.append({"q_id": qid, "answer_new": ans})

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    na = (out["answer_new"].str.strip() == NO_ANSWER).sum()
    L = out["answer_new"].str.len()
    print(f"done -> {args.out}  filled={filled}  abstain={na} ({na/len(out):.1%}) "
          f"meanlen={int(L.mean())}")


if __name__ == "__main__":
    main()
