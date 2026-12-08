#!/usr/bin/env bash
cd "$(dirname "$0")/.."
[ -f logs/qdrant.pid ] && kill "$(cat logs/qdrant.pid)" && rm logs/qdrant.pid && echo "Qdrant arrêté"
