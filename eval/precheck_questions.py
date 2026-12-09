"""Étape 3a-bis : pré-contrôle AUTOMATIQUE des brouillons, pour aider (pas remplacer) la relecture humaine.

  python eval/precheck_questions.py   -> eval/questions_precheck.jsonl

Pour chaque question :
  1. contrôles par CODE (déterministes) :
       - la réponse apparaît-elle dans le(s) chunk(s) gold ?  la citation de preuve est-elle mot pour mot ?
       - la réponse est-elle le titre du livre ?  la question renvoie-t-elle à « ce passage » ?
  2. hors_corpus : recherche dans TOUT le livre (dense top-8, filtre book) puis le juge (Large 4)
     dit si un passage répond — avec la citation, que l'humain peut vérifier ;
  3. traduction vietnamienne (question + réponse) pour faciliter la lecture ;
  4. suggestion keep / drop / check + raison (en vietnamien). L'HUMAIN décide.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qdrant_client import QdrantClient, models  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from config import (CHUNKS, COLLECTION_V0, EMBED_MODEL, GEN_MODEL, JUDGE_MODEL,  # noqa: E402
                    JUDGE_REASONING, QDRANT_URL, ROOT)
from llm import chat_json  # noqa: E402

DRAFT = ROOT / "eval" / "questions_draft.jsonl"
OUT = ROOT / "eval" / "questions_precheck.jsonl"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def answer_found(answer: str, text: str) -> bool:
    """Vrai si les mots significatifs de la réponse courte sont dans le texte."""
    words = [w for w in norm(answer).split() if len(w) > 3]
    t = norm(text)
    return bool(words) and sum(w in t for w in words) / len(words) >= 0.7


def translate(q: dict) -> dict:
    o, _ = chat_json([{"role": "user", "content":
        f"Traduis en vietnamien, fidèlement et simplement.\nQuestion : {q['question']}\nRéponse : {q['answer']}\n"
        'JSON : {"question_vi": ..., "answer_vi": ...}'}], GEN_MODEL, max_tokens=400, tag="precheck_translate")
    return o


def check_hors_corpus(q, book_chunks_search):
    passages = book_chunks_search(q)
    ctx = "\n\n".join(f"[{p['chunk_id']}]\n{p['text']}" for p in passages)
    o, _ = chat_json([{"role": "user", "content":
        f"Question sur un roman : « {q['question']} »\n\nPassages du roman :\n{ctx}\n\n"
        "Un de ces passages donne-t-il la réponse (même partiellement) ? Sois strict : il faut que le texte "
        "contienne l'information, pas qu'il la suggère.\n"
        'JSON : {"answered": bool, "chunk_id": "id ou null", "quote": "citation exacte courte ou null"}'}],
        JUDGE_MODEL, reasoning_effort=JUDGE_REASONING, max_tokens=3000, tag="precheck_hc")
    return o


def main():
    chunks = {c["chunk_id"]: c for c in map(json.loads, open(CHUNKS, encoding="utf-8"))}
    titles = {c["book"]: c["titre"] for c in chunks.values()}
    model = SentenceTransformer(EMBED_MODEL)
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)

    def search(q):
        v = model.encode("query: " + q["question"], normalize_embeddings=True)
        flt = models.Filter(must=[models.FieldCondition(key="book", match=models.MatchValue(value=q["book"]))])
        return [p.payload for p in client.query_points(COLLECTION_V0, query=v.tolist(), limit=8,
                                                       query_filter=flt, with_payload=True).points]

    drafts = [json.loads(l) for l in open(DRAFT, encoding="utf-8")]
    out = []
    for q in drafts:
        checks, problems = {}, []
        gold_text = " ".join(chunks[c]["text"] for c in q["gold_chunks"])
        titre = titles[q["book"]]

        if norm(q["answer"]) and (norm(q["answer"]) in norm(titre) or norm(titre.split(",")[0]) in norm(q["answer"])):
            problems.append("đáp án chính là tên sách → câu hỏi vô dụng")
        if re.search(r"\b(passage|extrait|ce texte|ci-dessus)\b", q["question"], re.I):
            problems.append("câu hỏi nhắc 'passage/texte' → không hiểu được nếu không có đoạn văn")

        if q["type"] == "factuel":
            checks["answer_in_gold"] = answer_found(q["answer"], gold_text)
            if not checks["answer_in_gold"]:
                problems.append("không tìm thấy đáp án trong chunk bằng chứng → kiểm tra lại")
        if q["type"] in ("factuel", "multi"):
            quotes = [p.strip(" «»\"") for p in q.get("evidence_quote", "").split("||")]
            checks["quote_verbatim"] = all(norm(p[:60]) in norm(gold_text) for p in quotes if p)
        if q["type"] == "hors_corpus":
            r = check_hors_corpus(q, search)
            checks["hc_answered_in_book"] = bool(r.get("answered"))
            checks["hc_evidence"] = {"chunk_id": r.get("chunk_id"), "quote": r.get("quote")}
            if r.get("answered"):
                problems.append(f"sách CÓ THỂ trả lời câu này (xem {r.get('chunk_id')}) → không phải hors_corpus")

        hard = [p for p in problems if "→ câu hỏi vô dụng" in p or "không hiểu được" in p or "CÓ THỂ trả lời" in p]
        suggestion = "drop" if hard else ("check" if problems else "keep")
        if q["type"] in ("multi", "chapitre") and suggestion == "keep":
            suggestion = "check"   # le code ne peut pas juger qu'une réponse multi/chapitre est juste : à lire
            problems.append("loại này code không tự kiểm được → đọc đáp án và đoạn văn")
        out.append({**q, **translate(q), "checks": checks, "problems": problems, "suggestion": suggestion})
        print(f"{q['id']} {q['type']:11s} -> {suggestion:5s} {'; '.join(problems)[:110]}")

    with open(OUT, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    from collections import Counter
    print(Counter((o["type"], o["suggestion"]) for o in out))


if __name__ == "__main__":
    main()
