"""Étape 1-2 : chunking + embedding dense + indexation Qdrant (baseline v0).

  python src/ingest.py            # chunk (si besoin) + embed + index dans livres_v0_dense

Choix (baseline volontairement naïve, cf. PROJET_RAG_fiable.md §3 étape 2) :
  - fenêtre fixe de 500 tokens, chevauchement 50, mesurée avec le tokenizer du
    modèle d'embedding (et non en mots : c'est le modèle qui tronque en tokens) ;
  - jamais de chunk à cheval sur deux chapitres ;
  - le texte embeddé est le texte brut : PAS de « Titre / Chapitre » en tête.
    C'est justement ce que testera v2 (contextual chunking).

Les chunk_id sont stables et lisibles (verne_tour_du_monde__c012__003). Les mêmes
chunks servent à toutes les versions v0..v4 : la vérité terrain de l'éval
(« la preuve est dans tel chunk_id ») reste donc valable d'une version à l'autre.
"""
import json
import time
import uuid

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from config import (CHAPTERS, CHUNK_OVERLAP, CHUNK_TOKENS, CHUNKS, COLLECTION_V0,
                    EMBED_DIM, EMBED_MODEL, QDRANT_URL, SEED)


def make_chunks() -> list[dict]:
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
    step = CHUNK_TOKENS - CHUNK_OVERLAP
    chunks = []
    for line in open(CHAPTERS, encoding="utf-8"):
        ch = json.loads(line)
        enc = tok(ch["text"], add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        n = len(offs)
        starts = list(range(0, max(n - CHUNK_OVERLAP, 1), step))
        for k, s in enumerate(starts):
            e = min(s + CHUNK_TOKENS, n)
            # Les offsets permettent de découper le texte ORIGINAL (pas un texte
            # re-détokenisé) : la citation montrée à l'utilisateur est exacte.
            text = ch["text"][offs[s][0]:offs[e - 1][1]]
            chunks.append(dict(
                chunk_id=f"{ch['book']}__c{ch['chap_idx']:03d}__{k:03d}",
                book=ch["book"], titre=ch["titre"], auteur=ch["auteur"],
                chap_idx=ch["chap_idx"], partie=ch["partie"], chapitre=ch["chapitre"],
                chapitre_titre=ch["chapitre_titre"], n_tokens=e - s, text=text))
    with open(CHUNKS, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return chunks


def point_id(chunk_id: str) -> str:
    # Qdrant n'accepte que des entiers ou des UUID comme id ; UUID5 = déterministe,
    # donc ré-indexer écrase au lieu de dupliquer.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def main():
    t0 = time.time()
    chunks = make_chunks()
    print(f"{len(chunks)} chunks -> {CHUNKS}  ({time.time()-t0:.0f}s)")

    model = SentenceTransformer(EMBED_MODEL)
    model.max_seq_length = 512
    texts = ["passage: " + c["text"] for c in chunks]   # préfixe e5 obligatoire
    t1 = time.time()
    vecs = model.encode(texts, batch_size=32, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True)
    print(f"embeddings {vecs.shape} sur {model.device} en {time.time()-t1:.0f}s")

    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    if client.collection_exists(COLLECTION_V0):
        client.delete_collection(COLLECTION_V0)
    client.create_collection(
        COLLECTION_V0,
        # vecteurs normalisés + cosinus = produit scalaire ; COSINE est l'usage e5.
        vectors_config=models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE),
    )
    # Index de payload : permettra le filtrage par livre/chapitre (nœud « analyse », étape 5).
    client.create_payload_index(COLLECTION_V0, "book", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION_V0, "chap_idx", models.PayloadSchemaType.INTEGER)
    client.upload_points(
        COLLECTION_V0,
        points=[models.PointStruct(id=point_id(c["chunk_id"]), vector=v.tolist(), payload=c)
                for c, v in zip(chunks, vecs)],
        batch_size=256,
    )
    n = client.count(COLLECTION_V0, exact=True).count
    print(f"Qdrant '{COLLECTION_V0}': {n} points  (total {time.time()-t0:.0f}s, seed={SEED})")


if __name__ == "__main__":
    main()
