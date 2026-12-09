"""Configuration centrale. Tout ce qui influence un résultat est ici, pour que
chaque expérience soit reproductible et qu'une ablation ne change qu'une chose."""
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
RAW = DATA / "raw"
CHAPTERS = DATA / "chapters.jsonl"   # 1 ligne = 1 chapitre (texte propre + métadonnées)
CHUNKS = DATA / "chunks.jsonl"       # 1 ligne = 1 chunk (identique pour toutes les versions v0..v4)

SEED = 42

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# Embedding dense multilingue (bon en français). e5 exige les préfixes
# "query: " / "passage: " : sans eux, la qualité baisse nettement.
EMBED_MODEL = "intfloat/multilingual-e5-base"   # 768 dimensions, max 512 tokens
EMBED_DIM = 768

# Baseline volontairement naïve : 500 tokens, chevauchement 50.
# 500 n'est pas arbitraire : e5 tronque à 512 tokens, préfixe + tokens spéciaux compris.
CHUNK_TOKENS = 500
CHUNK_OVERLAP = 50

COLLECTION_V0 = "livres_v0_dense"

# LLM via l'API Mistral (clé MISTRAL_API_KEY dans .env).
# Versions ÉPINGLÉES, jamais "-latest" : l'alias change de modèle sans prévenir
# (constaté le 8/12 : mistral-large-latest est devenu un modèle à raisonnement),
# ce qui casserait la comparabilité des ablations.
# 9/12 : mistral-large-2512 (Large 3) et medium-3-5 sont DÉPRÉCIÉS depuis le 31/10/2026, sans prix publié
# -> juge = Large 4 (toujours en mode raisonnement ; reasoning_effort="none" refusé, "low" accepté).
GEN_MODEL = "mistral-small-2603"     # Small 4 : génération, ~0,9 s, 0,15 $/0,60 $ par M tokens
JUDGE_MODEL = "mistral-large-4-0"    # Large 4 : juge, plus fort et différent du générateur (biais d'auto-préférence)
JUDGE_REASONING = "low"
CHEAP_MODEL = "mistral-small-2603"   # router / grader / verifier LangGraph (étape 5)
