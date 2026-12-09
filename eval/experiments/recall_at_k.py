# recall@k selon k (dense v0, questions brouillon avec preuve) + tokens de contexte envoyés au LLM.
# python eval/experiments/recall_at_k.py
import json, sys
sys.path.insert(0, 'src')
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from config import EMBED_MODEL, QDRANT_URL, COLLECTION_V0, CHUNK_TOKENS
m = SentenceTransformer(EMBED_MODEL)
cl = QdrantClient(url=QDRANT_URL, check_compatibility=False)
qs = [q for q in map(json.loads, open('eval/questions_draft.jsonl')) if q['gold_chunks']]
V = m.encode(['query: ' + q['question'] for q in qs], normalize_embeddings=True)
tops = [[p.payload['chunk_id'] for p in cl.query_points(COLLECTION_V0, query=v.tolist(), limit=20, with_payload=['chunk_id']).points] for v in V]
print(f"n={len(qs)} questions (brouillon)\n  k   recall@k   tokens de contexte ≈ k × {CHUNK_TOKENS}   coût entrée/question (Small 4, 0,15 $/M)")
for k in (1, 3, 5, 10, 20):
    r = sum(any(c in q['gold_chunks'] for c in t[:k]) for q, t in zip(qs, tops)) / len(qs)
    print(f"{k:3d}   {r:.2f}       {k*CHUNK_TOKENS:6d}                          {k*CHUNK_TOKENS*0.15/1e6:.5f} $")
