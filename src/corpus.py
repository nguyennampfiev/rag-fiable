"""Étape 1 : télécharger 5 romans français du domaine public (Project Gutenberg),
retirer l'en-tête et la licence Gutenberg, découper par chapitre.

Sortie : data/chapters.jsonl, une ligne par chapitre :
  {book, titre, auteur, chap_idx, partie, chapitre, chapitre_titre, text}

Pourquoi découper par chapitre AVANT de chunker ?
  - Un chunk ne doit jamais chevaucher deux chapitres, sinon sa métadonnée
    « chapitre » serait fausse et les questions « au chapitre 12 » impossibles.
  - chap_idx (numéro global 1..N) permet de répondre à « chapitre 12 » même quand
    le livre recommence la numérotation à chaque partie (Notre-Dame, Bel-Ami).
"""
import json
import re
import sys

import requests

from config import CHAPTERS, RAW

# Un livre = une config explicite. Les formats Gutenberg varient trop pour une
# règle unique ; une config lisible vaut mieux qu'une heuristique « magique ».
BOOKS = [
    dict(gid=800, book="verne_tour_du_monde", auteur="Jules Verne",
         titre="Le Tour du monde en quatre-vingts jours",
         start_after=r"^CE TOUR DU MONDE, SI CE N'EST LE BONHEUR$",  # fin de la table des matières
         start=r"^I$", end=r"^FIN$", title_style="upper"),
    dict(gid=19657, book="hugo_notre_dame", auteur="Victor Hugo",
         titre="Notre-Dame de Paris",
         start=r"^LIVRE PREMIER$", end=r"^NOTES$", title_style="upper"),
    dict(gid=57430, book="maupassant_bel_ami", auteur="Guy de Maupassant",
         titre="Bel-Ami",
         start=r"^PREMIÈRE PARTIE\.$", end=r"^FIN$", title_style=None),
    dict(gid=16852, book="zola_bonheur_des_dames", auteur="Émile Zola",
         titre="Au Bonheur des Dames",
         start_after=r"^XIV$", start=r"^I$", end=r"^\*\*\* END", title_style=None),
    dict(gid=17989, book="dumas_monte_cristo_t1", auteur="Alexandre Dumas",
         titre="Le Comte de Monte-Cristo, tome I",
         start_after=r"^Table des matières|^\s*XXXI\s", start=r"^I$",
         end=r"^FIN DU TOME PREMIER", title_style="line"),
]

ROMAN = re.compile(r"^[IVXLC]+\.?$")
PARENT = re.compile(r"^(LIVRE \S+|\S+ PARTIE)\.?$")
FOOTNOTE = re.compile(r"\[\d+\]")


def download(gid: int) -> str:
    path = RAW / f"pg{gid}.txt"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt", timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_text(encoding="utf-8-sig")


def find(lines, pattern, start=0):
    rx = re.compile(pattern)
    for i in range(start, len(lines)):
        if rx.search(lines[i].strip()):
            return i
    raise ValueError(f"motif introuvable : {pattern}")


def body_lines(text: str, cfg: dict) -> list[str]:
    lines = text.replace("\r\n", "\n").split("\n")
    s = find(lines, r"^\*\*\* START")  # retire l'en-tête Gutenberg
    if cfg.get("start_after"):
        s = find(lines, cfg["start_after"], s) + 1
    s = find(lines, cfg["start"], s)
    e = find(lines, cfg["end"], s + 1)  # retire FIN, notes, licence
    return lines[s:e]


def next_block(lines, i):
    """Renvoie (bloc de lignes non vides commençant après i, index après le bloc)."""
    while i < len(lines) and not lines[i].strip():
        i += 1
    j = i
    while j < len(lines) and lines[j].strip():
        j += 1
    return [l.strip() for l in lines[i:j]], j


def split_chapters(lines: list[str], cfg: dict) -> list[dict]:
    chapters, partie, cur = [], None, None
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        prev_blank = i == 0 or not lines[i - 1].strip()
        if prev_blank and PARENT.match(s):
            partie = s.rstrip(".").title()
            i += 1
            continue
        if prev_blank and ROMAN.match(s):
            numero = s.rstrip(".")
            titre = None
            block, j = next_block(lines, i + 1)
            if cfg["title_style"] == "upper" and block and len(block) <= 3 and \
                    all(l.upper() == l for l in block):
                titre, i = " ".join(block).rstrip("."), j
            elif cfg["title_style"] == "line" and len(block) == 1 and len(block[0]) < 80:
                titre, i = block[0].rstrip("."), j
            else:
                i += 1
            cur = dict(partie=partie, chapitre=numero, chapitre_titre=titre, lines=[])
            chapters.append(cur)
            continue
        if cur is not None:
            cur["lines"].append(lines[i])
        i += 1
    return chapters


def clean(lines: list[str]) -> str:
    text = "\n".join(lines)
    text = FOOTNOTE.sub("", text)
    # Paragraphes : lignes vides = séparateur ; on recolle les lignes coupées à 70 col.
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paras if p)


def main():
    out, stats = [], []
    for cfg in BOOKS:
        chaps = split_chapters(body_lines(download(cfg["gid"]), cfg), cfg)
        for k, c in enumerate(chaps, start=1):
            out.append(dict(book=cfg["book"], titre=cfg["titre"], auteur=cfg["auteur"],
                            gutenberg_id=cfg["gid"], chap_idx=k, partie=c["partie"],
                            chapitre=c["chapitre"], chapitre_titre=c["chapitre_titre"],
                            text=clean(c["lines"])))
        words = sum(len(o["text"].split()) for o in out if o["book"] == cfg["book"])
        stats.append((cfg["book"], len(chaps), words))
    with open(CHAPTERS, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"{'livre':28s} {'chapitres':>9s} {'mots':>9s}")
    for b, n, w in stats:
        print(f"{b:28s} {n:9d} {w:9d}")
    print(f"total : {len(out)} chapitres -> {CHAPTERS}")
    empty = [o for o in out if len(o["text"].split()) < 200]
    if empty:
        print("ATTENTION chapitres suspects (<200 mots) :", [(o['book'], o['chap_idx']) for o in empty])
        sys.exit(1)


if __name__ == "__main__":
    main()
