#!/usr/bin/env bash
# Démarre Qdrant sur le serveur (pas de démon Docker ici) via Apptainer.
# Sur une machine avec Docker : `docker compose up -d qdrant` fait la même chose.
# Le stockage est sur disque LOCAL : Qdrant déconseille NFS (mmap). L'index est
# reconstructible avec `python src/ingest.py`, donc ce n'est pas grave s'il est perdu.
set -euo pipefail
cd "$(dirname "$0")/.."
STORAGE="${QDRANT_STORAGE:-/var/tmp/$USER-qdrant}"
mkdir -p "$STORAGE/storage" "$STORAGE/snapshots" logs
if curl -s -m 2 http://localhost:6333/healthz >/dev/null; then echo "Qdrant déjà lancé"; exit 0; fi
nohup apptainer run --pwd /qdrant \
  --bind "$STORAGE/storage:/qdrant/storage" \
  --bind "$STORAGE/snapshots:/qdrant/snapshots" \
  qdrant/qdrant_v1.17.0.sif > logs/qdrant.log 2>&1 &
echo $! > logs/qdrant.pid
for i in $(seq 1 30); do
  curl -s -m 1 http://localhost:6333/healthz >/dev/null && { echo "Qdrant OK (pid $(cat logs/qdrant.pid)), storage=$STORAGE"; exit 0; }
  sleep 1
done
echo "Qdrant n'a pas démarré, voir logs/qdrant.log"; exit 1
