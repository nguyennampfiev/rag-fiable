# Expérience : effet du préfixe e5 côté question (questions brouillon factuel+multi, n=40).
# python eval/experiments/prefix_e5.py   — résultat 9/12 : query 0.38 | aucun 0.30 | passage 0.20 (recall@5)
import json, sys
sys.path.insert(0, 'src')
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from config import EMBED_MODEL, QDRANT_URL, COLLECTION_V0
m = SentenceTransformer(EMBED_MODEL)
cl = QdrantClient(url=QDRANT_URL, check_compatibility=False)
qs = [q for q in map(json.loads, open('eval/questions_draft.jsonl')) if q['type'] in ('factuel', 'multi')]
print(f"{len(qs)} questions brouillon (factuel+multi), passages indexés avec 'passage: '\n")
print(f"{'préfixe de la question':28s} recall@5   MRR")
for name, pre in [("'query: '  (correct)", "query: "), ("aucun préfixe", ""), ("'passage: ' (mauvais rôle)", "passage: ")]:
    vecs = m.encode([pre + q['question'] for q in qs], normalize_embeddings=True)
    hit = rr = 0
    for q, v in zip(qs, vecs):
        ids = [p.payload['chunk_id'] for p in cl.query_points(COLLECTION_V0, query=v.tolist(), limit=5, with_payload=['chunk_id']).points]
        ranks = [k for k, c in enumerate(ids, 1) if c in q['gold_chunks']]
        hit += bool(ranks); rr += 1 / ranks[0] if ranks else 0
    print(f"{name:28s} {hit/len(qs):.2f} ({hit}/{len(qs)})  {rr/len(qs):.2f}")
