"""Оптимизация сильной базы sample_submission под метрику Recall-L.

Метрика = BERTScore-recall(ответ, эталон) × штраф за длину (L=1 при ≤1.5×, →0 при ≥3×).
Recall не наказывает лишние токены в ответе, но штраф за длину — наказывает.
База (RAG-вывод сильной LLM) многословна (26% ответов >700 симв) и содержит
RAG-артефакты («Согласно Фрагменту 2», markdown), которых нет в эталоне.

Шаги:
 1) убрать RAG-артефакты и markdown-разметку (снижает длину, чистит текст);
 2) обрезать длинные ответы по ведущим предложениям до бюджета (LLM выносит суть
    вперёд → recall ключевых фактов сохраняется, штраф за длину снимается);
 3) абстиненцию базы сохраняем.

  python optimize_baseline.py --out submission.csv --cap 400
"""
from __future__ import annotations
import re, argparse
import pandas as pd

NO_ANSWER = "Нет ответа."
_SENT_RE = re.compile(r"(?<=[.!?…])\s+")

# RAG-артефакты (ссылки на «фрагменты», мета-обороты)
_ART = [
    re.compile(r"Согласно\s+предоставленн\w+\s+\w+\s*,?\s*", re.I),
    re.compile(r"Согласно\s+(предоставленны[мх]\s+)?[Фф]рагмент[ауе]?м?\s*\d*\s*,?\s*", re.I),
    re.compile(r"(Как\s+)?(указано|сказано|описано|говорится|следует|видно|гласит\w*)\s+(в|из)?\s*[Фф]рагмент[ауе]?\w*\s*\d*\s*,?\s*:?\s*", re.I),
    re.compile(r"[Фф]рагмент\w*\s*\d*\s*гласит\s*:?\s*", re.I),
    re.compile(r"[Вв]о?\s+[Фф]рагмент[еах]+\w*\s*\d*\s*(указано|сказано|говорится)?\s*:?\s*", re.I),
    re.compile(r"[Ии]з\s+[Фф]рагмент[ауе]\w*\s*\d*\s+следует\s*,?\s*", re.I),
    re.compile(r"На\s+основ[аеи]\w*\s+(предоставленны[хм]\s+)?(фрагмент\w*|данны[хм]|информаци\w+)\s*,?\s*", re.I),
    re.compile(r"\(?\s*[Фф]рагмент\w*\s*\d+\s*\)?", re.I),
    re.compile(r"[Фф]рагмент[ауеы]?\w*\s*\d+\s*,?", re.I),
]


def clean(text: str) -> str:
    t = text.replace("\r", "\n")
    # снять противоречивый префикс «Нет ответа.» у развёрнутых ответов;
    # если содержательного остатка нет — чистая абстиненция
    mph = re.match(r"\s*Нет\s+ответа[.!]*\s*", t, re.I)
    if mph:
        rest = t[mph.end():].strip()
        if len(rest) < 15:
            return NO_ANSWER
        t = rest
    # markdown
    t = t.replace("**", "").replace("__", "")
    t = re.sub(r"^[\s>]*[\*\-•]\s+", "", t, flags=re.M)   # маркеры списков в начале строк
    t = re.sub(r"[\*•]", "", t)
    t = re.sub(r"#{1,6}\s*", "", t)
    t = t.replace("→", " ").replace("✅", "").replace("\U0001F170️", "")
    # RAG-артефакты
    for rx in _ART:
        t = rx.sub("", t)
    # лишние кавычки вокруг цитат фрагментов
    t = re.sub(r'^[«"\'\s:,\-—]+', "", t)
    # пробелы/переводы строк
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    # снять непарные двойные кавычки (остатки выдранных цитат)
    if t.count('"') % 2 == 1:
        t = t.replace('"', "")
    t = re.sub(r'\s*"\s*$', "", t).strip(' "«»')
    # заглавная первая буква
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


def trim_to(text: str, cap: int) -> str:
    """Оставить ведущие предложения, пока не превысим cap (но хотя бы одно)."""
    if len(text) <= cap:
        return text
    sents = _SENT_RE.split(text)
    out, total = [], 0
    for s in sents:
        if out and total + len(s) + 1 > cap:
            break
        out.append(s); total += len(s) + 1
    res = " ".join(out).strip()
    # если первое предложение само длиннее cap — жёстко режем по границе слова
    if len(res) > cap * 1.4:
        res = res[:cap].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="sample_submission.csv")
    ap.add_argument("--out", default="submission_opt.csv")
    ap.add_argument("--cap", type=int, default=400, help="бюджет символов на ответ (0 = без обрезки)")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    col = [c for c in df.columns if c != "q_id"][0]
    rows = []
    for _, r in df.iterrows():
        s = str(r[col])
        if s.strip() == NO_ANSWER:
            rows.append({"q_id": int(r["q_id"]), "answer_new": NO_ANSWER}); continue
        c = clean(s)
        if args.cap:
            c = trim_to(c, args.cap)
        rows.append({"q_id": int(r["q_id"]), "answer_new": c or NO_ANSWER})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    L = out["answer_new"].str.len()
    na = (out["answer_new"] == NO_ANSWER).sum()
    print(f"done -> {args.out}  rows={len(out)} abstain={na} ({na/len(out):.1%}) "
          f"meanlen={L.mean():.0f} p50={int(L.median())} p90={int(L.quantile(.9))}")


if __name__ == "__main__":
    main()
