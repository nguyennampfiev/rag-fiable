"""Étape 3b : relecture HUMAINE des brouillons (la partie la plus importante de l'éval).

  python eval/review_questions.py              # relire (reprend là où on s'est arrêté)
  python eval/review_questions.py --finalize   # garder 15/type, split dev/test -> eval/questions.jsonl

Commandes pendant la relecture :
  [Entrée]   garder tel quel
  q          réécrire la question
  a          réécrire la réponse
  c          ajouter des chunk_ids gold (séparés par des espaces)
  g <mot>    chercher <mot> dans le livre (vérifier qu'un fait est VRAIMENT absent)
  d          rejeter (on demande une raison courte : elle alimente la leçon du jour)
  s          sauvegarder et quitter
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CHUNKS, ROOT, SEED  # noqa: E402

DRAFT = ROOT / "eval" / "questions_draft.jsonl"
REVIEWED = ROOT / "eval" / "questions_reviewed.jsonl"
FINAL = ROOT / "eval" / "questions.jsonl"
PER_TYPE, DEV_PER_TYPE = 15, 5

B, D, Y, R, G, X = "\033[1m", "\033[2m", "\033[33m", "\033[31m", "\033[32m", "\033[0m"


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def flags(q: dict, titre: str) -> list[str]:
    f = []
    ans = str(q.get("answer", ""))
    if titre.lower().split(",")[0] in ans.lower() or ans.strip(" .»«'\"*").lower() in titre.lower():
        f.append("la réponse est le titre du livre (question inutile)")
    if re.search(r"\b(passage|extrait|texte|ci-dessus)\b", q["question"], re.I):
        f.append("la question renvoie au passage : incompréhensible seule")
    if q["type"] == "hors_corpus":
        f.append("vérifier avec g <mot> que la réponse est VRAIMENT absente du livre")
    return f


def grep(chunks, word, limit=6):
    rx = re.compile(re.escape(word), re.I)
    n = 0
    for c in chunks:
        for m in rx.finditer(c["text"]):
            s = c["text"]
            print(f"  {D}{c['chunk_id']}{X} …{s[max(0, m.start()-140):m.start()]}{Y}{s[m.start():m.end()]}{X}{s[m.end():m.end()+140]}…")
            n += 1
            if n >= limit:
                print(f"  {D}(limite {limit} atteinte){X}")
                return
    if n == 0:
        print(f"  {G}aucune occurrence de « {word} » dans le livre{X}")


def review():
    drafts = load(DRAFT)
    done = {r["id"]: r for r in load(REVIEWED)}
    chunks = {c["chunk_id"]: c for c in load(CHUNKS)}
    by_book = collections.defaultdict(list)
    for c in chunks.values():
        by_book[c["book"]].append(c)

    todo = [q for q in drafts if q["id"] not in done]
    print(f"{len(done)} déjà relues, {len(todo)} restantes.\n")
    for i, q in enumerate(todo, 1):
        cs = by_book[q["book"]]
        titre = cs[0]["titre"]
        print("=" * 100)
        print(f"{B}{q['id']}  [{q['type']}]  {titre}{X}   ({i}/{len(todo)})")
        print(f"{B}Q :{X} {q['question']}")
        print(f"{B}R :{X} {q['answer']}")
        for k in ("key_points", "why_absent", "evidence_quote"):
            if q.get(k):
                print(f"{D}{k} : {q[k]}{X}")
        if q["type"] in ("factuel", "multi"):
            for cid in q["gold_chunks"]:
                print(f"{D}--- {cid} ---\n{chunks[cid]['text'][:700]}…{X}")
        elif q["type"] == "chapitre":
            print(f"{D}gold = {len(q['gold_chunks'])} chunks du chapitre (chap_idx={q['chap_idx']}){X}")
        for f in flags(q, titre):
            print(f"{R}⚠ {f}{X}")

        while True:
            cmd = input(f"{B}[Entrée]=garder  q/a/c=modifier  g <mot>=chercher  d=rejeter  s=quitter > {X}").strip()
            if cmd == "":
                q["status"] = "keep"
                break
            if cmd == "q":
                q["question"] = input("nouvelle question : ").strip() or q["question"]
                q["edited"] = True
            elif cmd == "a":
                q["answer"] = input("nouvelle réponse : ").strip() or q["answer"]
                q["edited"] = True
            elif cmd == "c":
                extra = [c for c in input("chunk_ids : ").split() if c in chunks]
                q["gold_chunks"] = sorted(set(q["gold_chunks"]) | set(extra))
                print(f"gold = {q['gold_chunks']}")
            elif cmd.startswith("g "):
                grep(cs, cmd[2:].strip())
            elif cmd == "d":
                q["status"] = "drop"
                q["drop_reason"] = input("raison (courte) : ").strip()
                break
            elif cmd == "s":
                print("Sauvegardé. Relancer la même commande pour continuer.")
                return
        with open(REVIEWED, "a", encoding="utf-8") as f:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print("Relecture terminée. Lancer : python eval/review_questions.py --finalize")


def finalize():
    rev = load(REVIEWED)
    rng = random.Random(SEED)
    final, report = [], []
    for t in ("factuel", "multi", "chapitre", "hors_corpus"):
        kept = [q for q in rev if q["type"] == t and q["status"] == "keep"][:PER_TYPE]
        rng.shuffle(kept)
        for j, q in enumerate(kept):
            q["split"] = "dev" if j < DEV_PER_TYPE else "test"
        final += kept
        dropped = [q for q in rev if q["type"] == t and q["status"] == "drop"]
        report.append(f"{t:12s} gardées {len(kept):2d}  rejetées {len(dropped):2d}"
                      + ("   ⚠ moins de 15 !" if len(kept) < PER_TYPE else ""))
    final.sort(key=lambda q: q["id"])
    with open(FINAL, "w", encoding="utf-8") as f:
        for q in final:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print("\n".join(report))
    print(collections.Counter(q["split"] for q in final), "->", FINAL)
    reasons = collections.Counter(q.get("drop_reason", "") for q in rev if q["status"] == "drop")
    print("raisons de rejet :", dict(reasons))


if __name__ == "__main__":
    finalize() if "--finalize" in sys.argv else review()
