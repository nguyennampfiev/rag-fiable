"""Pipeline RAG. v0 = baseline naïve : dense top-5 -> génération avec citations.

  from rag import RAG
  r = RAG("v0").ask("Quel est le nom du domestique de Phileas Fogg ?")

Les versions suivantes (v1 hybride, v2 contextuel, v3 rerank) ne changeront
QU'UNE chose à la fois, ici même, pour que l'ablation soit lisible.
"""
import re
import time

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import COLLECTION_V0, EMBED_MODEL, GEN_MODEL, QDRANT_URL
from llm import chat

TOP_K = 5
ABSTAIN = "Je ne sais pas d'après les documents fournis."

GEN_SYSTEM = f"""Tu es un assistant qui répond à des questions sur des romans français.
Règles :
- Réponds en français, uniquement à partir des extraits fournis, sans utiliser tes connaissances propres.
- Après chaque affirmation, cite l'extrait utilisé avec son identifiant entre crochets, par ex. [verne_tour_du_monde__c001__002].
- Si les extraits ne permettent pas de répondre, réponds exactement : « {ABSTAIN} »
- Sois concis (3 phrases maximum)."""

CITE = re.compile(r"\[([a-z0-9_]+__c\d{3}__\d{3})\]")


class RAG:
    def __init__(self, version: str = "v0"):
        self.version = version
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.qdrant = QdrantClient(url=QDRANT_URL, check_compatibility=False)

    def retrieve(self, question: str) -> list[dict]:
        qv = self.embedder.encode("query: " + question, normalize_embeddings=True)
        hits = self.qdrant.query_points(COLLECTION_V0, query=qv.tolist(), limit=TOP_K,
                                        with_payload=True).points
        return [dict(**h.payload, score=h.score) for h in hits]

    def generate(self, question: str, docs: list[dict]) -> dict:
        context = "\n\n".join(
            f"[{d['chunk_id']}] ({d['titre']}, chapitre {d['chapitre']})\n{d['text']}" for d in docs)
        msgs = [{"role": "system", "content": GEN_SYSTEM},
                {"role": "user", "content": f"Extraits :\n{context}\n\nQuestion : {question}"}]
        return chat(msgs, GEN_MODEL, max_tokens=400, tag=f"gen_{self.version}")

    def ask(self, question: str) -> dict:
        t0 = time.time()
        docs = self.retrieve(question)
        t_ret = (time.time() - t0) * 1000
        gen = self.generate(question, docs)
        retrieved_ids = [d["chunk_id"] for d in docs]
        # On ne garde que les citations qui pointent vers un extrait réellement fourni.
        citations = [c for c in dict.fromkeys(CITE.findall(gen["text"])) if c in retrieved_ids]
        return dict(
            answer=gen["text"], citations=citations, retrieved=retrieved_ids,
            abstained=ABSTAIN.rstrip(".").lower() in gen["text"].lower(),
            cost_usd=gen["cost_usd"], tokens_in=gen["tokens_in"], tokens_out=gen["tokens_out"],
            latency_ms=round(t_ret + gen["latency_ms"]), retrieval_ms=round(t_ret),
            gen_cached=gen["cached"])
