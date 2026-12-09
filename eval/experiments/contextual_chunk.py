"""Expérience : mettre l'info du payload (titre / chapitre) DANS le texte encodé (= idée de la v2).

  python eval/experiments/contextual_chunk.py

Compare, sur les questions BROUILLON (non relues : exploratoire, pas pour le rapport) :
  A. dense v0            : "passage: " + texte
  B. dense + contexte    : "passage: " + "Titre — Partie, Chapitre XII (12) : titre du chapitre\\n" + texte
  C. dense v0 + filtre   : filtre Qdrant book + chap_idx = la VRAIE valeur (borne haute « oracle »)

Mêmes chunks, mêmes chunk_ids : seule la façon d'encoder change (une seule variable).
Attention : avec l'en-tête, la plupart des chunks dépassent 512 tokens -> e5 tronque la FIN
(jusqu'à 54 tokens), récupérée en général par le chevauchement de 50 tokens du chunk suivant.

Résultat 9/12 (brouillons, exploratoire) :
  type           n   A dense v0   B dense+contexte   C v0+filtre oracle
  chapitre      20   0.20 (4)     0.60 (12)          1.00 (20)
  factuel+multi 40   0.38 (15)    0.28 (11)          -
Hypothèse « troncature » rejetée (contextual_lost.py : preuves perdues aux tokens 28 et 76).
Hypothèse restante : le titre, présent dans la question ET dans chaque chunk, domine la similarité.
"""
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from qdrant_client import QdrantClient, models  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from config import CHUNKS, COLLECTION_V0, EMBED_DIM, EMBED_MODEL, QDRANT_URL, ROOT  # noqa: E402

COLL_CTX = "exp_dense_ctx"


def header(c: dict) -> str:
    partie = (c["partie"] + ", ") if c["partie"] else ""
    titre_ch = (" : " + c["chapitre_titre"]) if c["chapitre_titre"] else ""
    return f"{c['titre']} — {partie}Chapitre {c['chapitre']} ({c['chap_idx']}){titre_ch}\n"


def build(model, client, chunks):
    if client.collection_exists(COLL_CTX) and client.count(COLL_CTX).count == len(chunks):
        return
    vecs = model.encode(["passage: " + header(c) + c["text"] for c in chunks], batch_size=32,
                        normalize_embeddings=True, show_progress_bar=False)
    if client.collection_exists(COLL_CTX):
        client.delete_collection(COLL_CTX)
    client.create_collection(COLL_CTX, vectors_config=models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE))
    client.upload_points(COLL_CTX, points=[
        models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])), vector=v.tolist(),
                           payload={"chunk_id": c["chunk_id"]}) for c, v in zip(chunks, vecs)])


def evaluate(model, client, qs, coll, use_filter=False):
    vecs = model.encode(["query: " + q["question"] for q in qs], normalize_embeddings=True)
    hit = rr = 0.0
    for q, v in zip(qs, vecs):
        flt = None
        if use_filter:
            book, k = q["gold_chunks"][0].split("__c")[0], int(q["gold_chunks"][0].split("__c")[1][:3])
            flt = models.Filter(must=[models.FieldCondition(key="book", match=models.MatchValue(value=book)),
                                      models.FieldCondition(key="chap_idx", match=models.MatchValue(value=k))])
        ids = [p.payload["chunk_id"] for p in client.query_points(
            coll, query=v.tolist(), limit=5, query_filter=flt, with_payload=["chunk_id"]).points]
        ranks = [i for i, c in enumerate(ids, 1) if c in q["gold_chunks"]]
        hit += bool(ranks)
        rr += 1 / ranks[0] if ranks else 0
    return hit / len(qs), rr / len(qs), int(hit)


def main():
    model = SentenceTransformer(EMBED_MODEL)
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    chunks = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]
    build(model, client, chunks)
    qs = [json.loads(l) for l in open(ROOT / "eval" / "questions_draft.jsonl", encoding="utf-8")]
    groups = {"chapitre": [q for q in qs if q["type"] == "chapitre"],
              "factuel+multi": [q for q in qs if q["type"] in ("factuel", "multi")]}
    print(f"{'type':15s} {'n':>3s}  {'A dense v0':>16s}  {'B dense+contexte':>16s}  {'C v0+filtre oracle':>18s}")
    for name, g in groups.items():
        a = evaluate(model, client, g, COLLECTION_V0)
        b = evaluate(model, client, g, COLL_CTX)
        c = evaluate(model, client, g, COLLECTION_V0, use_filter=True) if name == "chapitre" else None
        f = lambda r: f"R@5 {r[0]:.2f} ({r[2]:2d})" if r else "-"
        print(f"{name:15s} {len(g):3d}  {f(a):>16s}  {f(b):>16s}  {f(c):>18s}")


if __name__ == "__main__":
    main()
