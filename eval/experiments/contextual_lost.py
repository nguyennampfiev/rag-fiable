# Analyse des questions perdues/gagnées entre dense v0 et dense+contexte (hypothèse troncature : REJETÉE, preuves en début de chunk).
import json, sys
sys.path.insert(0,'src')
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from transformers import AutoTokenizer
from config import EMBED_MODEL, QDRANT_URL, COLLECTION_V0
m=SentenceTransformer(EMBED_MODEL); tok=AutoTokenizer.from_pretrained(EMBED_MODEL)
cl=QdrantClient(url=QDRANT_URL, check_compatibility=False)
ch={c['chunk_id']:c for c in map(json.loads,open('data/chunks.jsonl'))}
qs=[q for q in map(json.loads,open('eval/questions_draft.jsonl')) if q['type'] in('factuel','multi')]
V=m.encode(['query: '+q['question'] for q in qs],normalize_embeddings=True)
def top(coll,v): return [p.payload['chunk_id'] for p in cl.query_points(coll,query=v.tolist(),limit=5,with_payload=['chunk_id']).points]
for q,v in zip(qs,V):
    a=any(c in q['gold_chunks'] for c in top(COLLECTION_V0,v)); b=any(c in q['gold_chunks'] for c in top('exp_dense_ctx',v))
    if a!=b:
        # position (en tokens) de la preuve dans le chunk gold : la troncature coupe après ~450 tokens
        g=ch[q['gold_chunks'][0]]; quote=q.get('evidence_quote','').split('||')[0].strip()[:40]
        pos=g['text'].find(quote); tokpos=len(tok(g['text'][:pos],add_special_tokens=False)['input_ids']) if pos>=0 else None
        print(f"{'PERDU ' if a else 'GAGNÉ'} {q['id']} {q['type']:7s} preuve au token {tokpos} / {g['n_tokens']}  | {q['question'][:70]}")
