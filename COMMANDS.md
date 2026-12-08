# Journal des commandes

Toutes les commandes, dans l'ordre, pour pouvoir tout rejouer.

## Étape 1 — setup, corpus, ingestion (mar. 8/12)

```bash
# Environnement (Python 3.11 via uv)
uv venv --python 3.11 .venv && uv sync
# Versions installées : qdrant-client 1.20.0, sentence-transformers 6.3.0,
# torch 2.15.0, transformers 5.27.0 ; serveur Qdrant 1.17.0

# Caches hors $HOME
export HF_HOME=/nfs/scratch/ctluong/.hf-cache
export APPTAINER_CACHEDIR=/nfs/scratch/ctluong/.apptainer-cache

# Qdrant (pas de démon Docker sur le serveur -> Apptainer, même image que docker-compose.yml)
apptainer -q pull qdrant/qdrant_v1.17.0.sif docker://qdrant/qdrant:v1.17.0
./scripts/qdrant_start.sh          # stockage local /var/tmp/$USER-qdrant (Qdrant déconseille NFS)

# Corpus : 5 romans Gutenberg FR -> data/chapters.jsonl
.venv/bin/python src/corpus.py

# Chunking 500/50 + embedding e5-base (CPU, 16 threads) + index Qdrant livres_v0_dense
OMP_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false .venv/bin/python src/ingest.py
```

### Clé Mistral (8/12)
```bash
# Clé créée sur console.mistral.ai/api-keys : expiration 15/12, plafond 10 €/mois.
# .env : MISTRAL_API_KEY=...   (jamais commité)
curl -s -H "Authorization: Bearer $MISTRAL_API_KEY" https://api.mistral.ai/v1/models
```
Test « qui est Passepartout ? » (temperature 0) :

| modèle | latence | tokens in/out | sortie |
|---|---|---|---|
| mistral-small-2603 | 884 ms | 36/38 | texte |
| mistral-medium-2604 | 662 ms | 36/36 | texte |
| mistral-large-2512 | 3134 ms | 24/42 | texte |
| mistral-large-latest (= large-4, raisonnement) | 2198 ms | 36/60 | blocs `thinking`, réponse coupée à max_tokens=60 |

Choix : versions épinglées (voir src/config.py).
