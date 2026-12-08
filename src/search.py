"""Recherche dense à la main, pour comprendre (et voir échouer) la baseline.

  python src/search.py "Quel est le nom du domestique de Phileas Fogg ?"
  python src/search.py "Que se passe-t-il au chapitre 12 ?" --book verne_tour_du_monde
"""
import argparse

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from config import COLLECTION_V0, EMBED_MODEL, QDRANT_URL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--book", help="filtre Qdrant sur le payload 'book'")
    a = ap.parse_args()

    model = SentenceTransformer(EMBED_MODEL)
    qv = model.encode("query: " + a.question, normalize_embeddings=True)  # préfixe e5 côté question
    flt = None
    if a.book:
        flt = models.Filter(must=[models.FieldCondition(key="book", match=models.MatchValue(value=a.book))])
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    hits = client.query_points(COLLECTION_V0, query=qv.tolist(), limit=a.k,
                               query_filter=flt, with_payload=True).points
    for rank, h in enumerate(hits, 1):
        p = h.payload
        print(f"#{rank}  score={h.score:.3f}  {p['chunk_id']}  ({p['titre']}, ch. {p['chapitre']})")
        print("     " + p["text"][:240].replace("\n", " ") + " ...\n")


if __name__ == "__main__":
    main()
