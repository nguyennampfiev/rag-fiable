"""Nœud « analyse » (prototype de l'étape 5) : question -> filtre Qdrant.

  python src/analyse.py "Que se passe-t-il au chapitre 12 du Tour du monde ?"

Deux temps, volontairement séparés :
  1. le LLM (petit, bon marché) EXTRAIT ce que l'utilisateur a dit : livre, partie, numéro de chapitre ;
  2. le CODE (déterministe) traduit ça en identifiants internes (book slug, chap_idx) grâce aux
     métadonnées des chunks. Le LLM ne devine jamais un chap_idx : il ne connaît pas notre numérotation.

Pourquoi pas une regex « chapitre (\\d+) » ? Elle rate « douzième chapitre », « chap. XII »,
« le roman de Verne »... Le LLM est robuste à la formulation ; le code reste maître de la traduction.

Risque à connaître : un filtre FAUX est pire que pas de filtre (il exclut la bonne réponse).
D'où : on ne filtre que si le LLM est sûr, sinon on laisse la recherche dense faire.
"""
import json
import sys
from functools import lru_cache

from config import CHEAP_MODEL, CHUNKS
from llm import chat_json

ORDINAUX = {"premier": 1, "première": 1, "deuxième": 2, "second": 2, "seconde": 2, "troisième": 3,
            "quatrième": 4, "cinquième": 5, "sixième": 6, "septième": 7, "huitième": 8,
            "neuvième": 9, "dixième": 10, "onzième": 11}
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s: str) -> int:
    total, prev = 0, 0
    for ch in reversed(s):
        v = ROMAN[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


@lru_cache(maxsize=1)
def catalog():
    """(book -> titre, auteur) et (book, n° de partie|None, n° de chapitre) -> chap_idx, depuis les chunks."""
    books, index = {}, {}
    for line in open(CHUNKS, encoding="utf-8"):
        c = json.loads(line)
        books[c["book"]] = (c["titre"], c["auteur"])
        # « Deuxième Partie » (ordinal en 1er) ou « Livre Troisième » (ordinal en dernier)
        partie = next((ORDINAUX[w.lower()] for w in c["partie"].split() if w.lower() in ORDINAUX), None) \
            if c["partie"] else None
        index[(c["book"], partie, roman_to_int(c["chapitre"]))] = c["chap_idx"]
    return books, index


def analyse(question: str) -> dict:
    books, index = catalog()
    liste = "\n".join(f"- {slug} : « {t} » ({a})" for slug, (t, a) in books.items())
    prompt = f"""Livres disponibles :
{liste}

Question : « {question} »

Extrais, uniquement si la question les mentionne ou les implique sans ambiguïté :
- "book" : l'identifiant du livre (un personnage célèbre suffit, ex. Quasimodo -> Notre-Dame) ; sinon null
- "partie" : numéro de la partie ou du livre interne (« deuxième partie » -> 2, « livre troisième » -> 3) ; sinon null
- "chapitre" : numéro du chapitre en chiffres arabes (« XII » ou « douzième » -> 12) ; sinon null
- "confiance" : "haute" ou "basse"
JSON : {{"book": ..., "partie": ..., "chapitre": ..., "confiance": ...}}"""
    ext, meta = chat_json([{"role": "user", "content": prompt}], CHEAP_MODEL, max_tokens=150, tag="analyse")

    filtre = {}
    if ext.get("book") in books and ext.get("confiance") == "haute":
        filtre["book"] = ext["book"]
        if ext.get("chapitre"):
            k = index.get((ext["book"], ext.get("partie"), int(ext["chapitre"])))
            if k:
                filtre["chap_idx"] = k   # traduction faite par le CODE, pas par le LLM
    return dict(extraction=ext, filtre=filtre, cost_usd=meta["cost_usd"], latency_ms=meta["latency_ms"])


if __name__ == "__main__":
    for q in sys.argv[1:]:
        r = analyse(q)
        print(f"Q : {q}\n   LLM extrait : {r['extraction']}\n   -> filtre Qdrant : {r['filtre']}"
              f"   ({r['latency_ms']} ms, {r['cost_usd']:.5f} $)\n")
