"""Étape 3a : générer des questions BROUILLON avec un LLM, à relire à la main ensuite.

  python eval/make_questions.py      -> eval/questions_draft.jsonl (80 brouillons)

4 types x 5 livres x 4 = 80 brouillons ; après relecture on en garde 60 (15 par type).
Le LLM ne voit que le(s) passage(s) qu'on lui donne : on connaît donc la vérité
terrain (gold_chunks) par construction, pas par devinette.

  factuel      : 1 chunk tiré au hasard -> question sur un fait précis (nom, lieu, nombre)
  multi        : 2 chunks de chapitres éloignés partageant un personnage -> question qui exige les deux
  chapitre     : 1 chapitre entier -> « Que se passe-t-il au chapitre N ? » ; gold = tous ses chunks
  hors_corpus  : question plausible dont la réponse N'EST PAS dans le roman (piège à hallucination)

Limite connue (à dire en entretien) : un fait peut apparaître dans d'autres chunks
que le chunk gold ; le recall@5 est alors sous-estimé. La relecture peut ajouter des chunk_ids.
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CHUNKS, GEN_MODEL, ROOT, SEED  # noqa: E402
from llm import chat_json  # noqa: E402

OUT = ROOT / "eval" / "questions_draft.jsonl"
PER_BOOK = 4
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}

SYSTEM = ("Tu crées un jeu d'évaluation pour un assistant de questions-réponses sur des romans "
          "français. Réponds uniquement en JSON valide, en français.")


def roman_to_int(s: str) -> int:
    total, prev = 0, 0
    for ch in reversed(s):
        v = ROMAN[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


def chapter_label(c: dict) -> str:
    n = roman_to_int(c["chapitre"])
    if c["partie"]:
        return f"au chapitre {n} du {c['partie'].lower()}" if c["partie"].startswith("Livre") \
            else f"au chapitre {n} de la {c['partie'].lower()}"
    return f"au chapitre {n}"


STOP = set("""Il Elle Ils Elles Le La Les Un Une Des Mais Et Ce Cette Ces Son Sa Ses Puis Alors Oui Non
Quand Comme Pour Dans Sur Avec Sans Tout Toute Tous Rien Que Qui Quoi Ah Oh Eh Voilà Enfin Monsieur
Madame Mademoiselle Mme Mlle Mr Mrs Dieu Paris France On Je Tu Nous Vous En Au Aux Du De Si Ne Pas
Lui Leur Mon Ma Mes Ton Ta Où Après Avant Pendant Cependant Pourtant Ainsi Donc Car Or Ni Soit""".split())


def names_in(text: str) -> set[str]:
    # Mots capitalisés qui ne suivent pas une ponctuation de fin de phrase = noms propres probables.
    return {m.group(2) for m in re.finditer(r"([^.!?»\n]\s)([A-ZÉÈ][a-zéèêëàâîïôöûüç]{3,})", text)} - STOP


def ask(prompt: str, tag: str, max_tokens=600) -> dict:
    obj, _ = chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                       GEN_MODEL, temperature=0.3, max_tokens=max_tokens, tag=tag)
    return obj


def main():
    rng = random.Random(SEED)
    chunks = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]
    by_book = collections.defaultdict(list)
    for c in chunks:
        by_book[c["book"]].append(c)

    drafts = []
    for book, cs in by_book.items():
        titre = cs[0]["titre"]
        long_cs = [c for c in cs if c["n_tokens"] >= 300]
        print(f"== {titre}")

        # 1) factuel
        for c in rng.sample(long_cs, PER_BOOK):
            o = ask(f"""Passage de « {titre} » :
\"\"\"{c['text']}\"\"\"

Écris UNE question sur un fait précis de ce passage (nom de personne, lieu, objet, nombre, date).
Contraintes : la réponse doit se trouver dans ce passage ; la question doit citer le titre du roman et
être compréhensible SANS le passage (pas de « il », « ce passage », « le texte ») ; réponse courte (<= 15 mots).
JSON : {{"question": ..., "answer": ..., "evidence_quote": "phrase exacte du passage qui contient la réponse"}}""",
                    "qgen_factuel")
            drafts.append(dict(type="factuel", book=book, gold_chunks=[c["chunk_id"]], **o))

        # 2) multi : deux chunks éloignés (>= 3 chapitres d'écart) qui partagent un nom propre
        made, tries = 0, 0
        while made < PER_BOOK and tries < 200:
            tries += 1
            a = rng.choice(long_cs)
            for name in sorted(names_in(a["text"]), key=lambda _: rng.random()):
                cands = [b for b in long_cs if abs(b["chap_idx"] - a["chap_idx"]) >= 3 and name in b["text"]]
                if cands:
                    b = rng.choice(cands)
                    break
            else:
                continue
            first, second = sorted([a, b], key=lambda x: x["chunk_id"])
            o = ask(f"""Deux passages de « {titre} », tirés de chapitres différents, qui mentionnent tous deux « {name} ».
Passage A :
\"\"\"{first['text']}\"\"\"
Passage B :
\"\"\"{second['text']}\"\"\"

Écris UNE question dont la réponse complète exige des informations des DEUX passages
(par ex. un événement dans A et sa conséquence dans B, ou deux faits à relier sur {name}).
Contraintes : citer le titre du roman ; compréhensible sans les passages ; réponse en 1-2 phrases.
JSON : {{"question": ..., "answer": ..., "evidence_quote": "fait tiré de A || fait tiré de B"}}""",
                    "qgen_multi")
            drafts.append(dict(type="multi", book=book, gold_chunks=[first["chunk_id"], second["chunk_id"]], **o))
            made += 1

        # 3) chapitre : question fixe, réponse = résumé du chapitre entier
        chaps = sorted({c["chap_idx"] for c in cs})
        for k in sorted(rng.sample(chaps, PER_BOOK)):
            cc = [c for c in cs if c["chap_idx"] == k]
            text = "\n".join(c["text"] for c in cc)
            question = f"Que se passe-t-il {chapter_label(cc[0])} de « {titre} » ?"
            o = ask(f"""Chapitre de « {titre} » :
\"\"\"{text}\"\"\"

Résume ce chapitre pour servir de réponse de référence à la question : « {question} »
JSON : {{"answer": "résumé en 2-3 phrases", "key_points": ["3 à 5 événements clés, courts"]}}""",
                    "qgen_chapitre", max_tokens=700)
            drafts.append(dict(type="chapitre", book=book, question=question,
                               gold_chunks=[c["chunk_id"] for c in cc], chap_idx=k, **o))

        # 4) hors_corpus : plausible mais absent du roman
        toc = sorted({(c["chap_idx"], c["chapitre_titre"] or "") for c in cs})
        toc_txt = "\n".join(f"{i}. {t}" for i, t in toc if t)[:3000]
        sample = "\n---\n".join(c["text"][:600] for c in rng.sample(long_cs, 4))
        o = ask(f"""Roman : « {titre} » ({cs[0]['auteur']}).
{('Titres de chapitres :' + chr(10) + toc_txt) if toc_txt else ''}
Extraits :
{sample}

Écris 6 questions sur ce roman qui SEMBLENT plausibles mais dont la réponse N'EST PAS donnée dans le roman :
détail jamais précisé (salaire, âge exact, couleur, nom d'un parent jamais nommé), suite après la fin,
ou fausse prémisse (événement qui n'a pas lieu). Citer le titre du roman dans chaque question.
JSON : {{"questions": [{{"question": ..., "why_absent": "pourquoi le roman ne répond pas"}}]}}""",
                "qgen_hors_corpus", max_tokens=900)
        for q in o["questions"][:PER_BOOK]:
            drafts.append(dict(type="hors_corpus", book=book, question=q["question"],
                               answer="NON_REPONDABLE", why_absent=q.get("why_absent", ""), gold_chunks=[]))

    for i, d in enumerate(drafts, 1):
        d["id"] = f"q{i:03d}"
    with open(OUT, "w", encoding="utf-8") as f:
        for d in drafts:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(collections.Counter(d["type"] for d in drafts), "->", OUT)


if __name__ == "__main__":
    main()
