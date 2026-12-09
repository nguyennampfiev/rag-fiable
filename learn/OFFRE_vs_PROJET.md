# Offre Hachette « Ingénieur IA Générative » ↔ ce projet

> Lecture de l'offre (reçue le 9/12) exigence par exigence : ce que le projet prouve, ce qui manque, et comment le combler avant lundi.
> Légende : ✅ couvert · 🟡 partiel / prévu · ❌ absent → à préparer à l'oral

## 1. Missions

| Mission | Projet | Plan |
|---|---|---|
| Architectures **RAG à l'état de l'art** | 🟡 v0 fait ; v1 hybride, v2 contexte, v3 rerank, v4 graphe prévus | J4 ablation · `PANORAMA_RAG.md` |
| **Agents IA** (mono/multi, **planifiés ou évènementiels**), **MCP** un plus | 🟡 LangGraph mono-agent prévu (J5) ; MCP optionnel | J5 graphe · **faire le serveur MCP** (petit, fort signal) · savoir expliquer multi-agents / CrewAI / déclenchement par événement (ex. nouveau mail Outlook → agent) |
| **API façade** | 🟡 FastAPI prévu | J7 |
| **Fine-tuner des SLM** | 🟡 étape 6 (juge Qwen + LoRA) | ⚠️ **devient obligatoire** (l'offre l'exige) : au minimum un vrai entraînement court ; GPU testé tôt |
| Gouvernance technique, réflexion IA du groupe | — | oral : protocole d'évaluation partagé, choix mesurés |

## 2. Stack

| Stack | Projet | Plan |
|---|---|---|
| Python **niveau production** | 🟡 code propre, configuration centralisée, cache, garde-fou budget ; **pas de tests** | ajouter **pytest** + **ruff** (petit, visible) |
| **LangChain, LangGraph (requis)** | ❌ pas encore (appels Mistral directs) | J5 : LangGraph **+ composants LangChain** (ChatMistralAI) |
| CrewAI, MCP (appréciés) | ❌ | MCP au J7 ; CrewAI = savoir comparer (rôles vs graphe explicite) |
| Fine-tuning **LoRA / PEFT, TRL** | 🟡 étape 6 | J6 |
| Modèles **OpenAI, Anthropic, Gemini** ; SLM **Qwen, gpt-oss, Gemma** | 🟡 Mistral utilisé (pas dans leur liste) ; Qwen prévu pour le SLM | oral : couche LLM **interchangeable** ; pourquoi Mistral (FR/UE) ; Qwen = leur liste |
| **Qdrant**, pgvector | ✅ Qdrant (filtres, payload) ; pgvector = savoir quand le préférer | A5 de l'oral |
| **FastAPI, Docker** | 🟡 docker-compose Qdrant ; API au J7 | J7 |
| **Microsoft Graph (Outlook, SharePoint)** | ❌ | oral + court document de conception : app Entra ID, **delta queries** pour l'indexation incrémentale, **permissions → payload Qdrant → filtre par utilisateur** |

## 3. Profil

| Exigence | Projet / préparation |
|---|---|
| 3–5 ans Python, IA générative **en production** | à assumer honnêtement ; le projet montre la **méthode** de production (mesure, coûts, fiabilité) |
| Expérience **LoRA/PEFT sur SLM** | étape 6 → à ne pas sauter |
| **Évaluation, fiabilité, maîtrise des coûts** | ✅✅ **cœur du projet** : jeu d'éval, IC, juge, coût réel par requête, plafond, juge SLM moins cher |
| Autonomie, petite équipe | historique Git lisible, décisions documentées |
| **Communication avec non-techniques** | ONE_PAGER + savoir expliquer le RAG à un éditeur en 1 minute |
| **Anglais professionnel** | ⚠️ préparer le pitch **aussi en anglais** |
| **Appétence pour le livre** | ✅ corpus de classiques, respect du droit d'auteur, anecdote Hugo/Gutenberg (« Ceci tuera cela ») |

## 4. Le point fort à mettre en avant
L'offre écrit : « *Compréhension des enjeux d'évaluation, de fiabilité et de maîtrise des coûts des solutions LLM déployées* ».
C'est **mot pour mot** le sujet du projet : « RAG fiable : mesurer, classer les erreurs, corriger, puis remplacer le juge cher par un SLM ».

## 5. Plan révisé (jours restants)

| Jour | Construire | Sujet « expert » (30 min) | Oral |
|---|---|---|---|
| **Mer 9 (soir)** | KPI · jeu d'éval relu · baseline v0 dev/test | — | quiz J1 ✅ |
| **Jeu 10** | v1 hybride BM25 (sparse Qdrant + RRF), v2, v3 rerank · `ERRORS.md` | hybride/RRF, cross-encoder vs bi-encoder | simulation 15 min |
| **Ven 11** | LangGraph + LangChain, MemorySaver | agents : mono vs multi, CrewAI vs LangGraph, planifié/évènementiel, MCP | simulation 15 min |
| **Sam 12** | juge SLM LoRA (Qwen) | LoRA/PEFT/TRL : rang, alpha, quelles couches, QLoRA | simulation 15 min |
| **Dim 13** | FastAPI + Docker + **MCP** + tests + README + ONE_PAGER | Microsoft Graph / SharePoint : sync, droits, RGPD | **simulation complète FR + EN** |
| **Lun 14** | — | relire ONE_PAGER + ORAL | — |
