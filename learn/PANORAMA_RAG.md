# Panorama RAG — techniques et problèmes de production

> But : connaître **le paysage**, savoir **où se place ce projet**, et dire honnêtement ce qu'il ne couvre pas.
> En entretien, on n'a pas besoin d'avoir tout implémenté : il faut savoir **pourquoi** on choisit une technique et **comment on mesure** si elle aide.
> Note : état des connaissances jusqu'à mi-2026 ; vérifier les nouveautés récentes avant l'entretien.

---

## 1. Carte des techniques RAG

### 1.1 Améliorer la RECHERCHE (retrieval)
| Technique | Idée | Dans ce projet |
|---|---|---|
| **Hybride dense + BM25** (fusion RRF) | le sens (dense) + les mots exacts (BM25) : noms propres, numéros | **v1** |
| **Contextual chunking / contextual retrieval** | ajouter titre/chapitre/résumé au chunk avant l'embedding | **v2** (mesuré : chapitre 0,20→0,60, factuel 0,38→0,28 sur brouillons) |
| **Reranking** (cross-encoder) | chercher 20, reclasser finement, garder 5 | **v3** (justifié : recall@20 = 0,55 vs recall@5 = 0,32) |
| **Filtres de métadonnées / self-query** | un LLM extrait livre/chapitre → filtre exact | `src/analyse.py`, nœud analyse (J5) |
| **Réécriture de requête / multi-query / HyDE** | reformuler, ou générer une réponse hypothétique et chercher avec | nœud rewrite (J5) |
| **Small-to-big / parent-child** | chercher sur petits chunks, envoyer le grand passage autour | idée pour la suite |
| **Late interaction (ColBERT)** | un vecteur par token, comparaison fine | non (cité seulement) |

### 1.2 Questions MULTI-HOP (plusieurs passages à relier)
- **Problème :** « Pourquoi Fix suit-il Fogg, et qu'arrive-t-il à la fin ? » : la réponse est dans 2 chapitres éloignés ; une seule recherche ramène rarement les deux.
- **Techniques :**
  - **décomposition** en sous-questions (« pourquoi Fix suit Fogg ? » puis « que se passe-t-il à la fin ? ») ;
  - **recherche itérative** : chercher → raisonner → chercher encore avec ce qu'on a appris ;
  - **GraphRAG** : graphe d'entités et de relations, pour suivre un personnage à travers le livre.
- **Dans ce projet :** type de question `multi` (mesuré séparément) + boucle grade/rewrite de LangGraph.

### 1.3 RAG AGENTIQUE
- **Idée :** le LLM ne fait plus « une recherche puis une réponse ». Il **décide** : faut-il chercher ? avec quel filtre ? les passages sont-ils pertinents ? faut-il recommencer ? la réponse est-elle fondée ?
- **Patterns connus :**
  - **Adaptive RAG** : router selon le type de question ;
  - **Corrective RAG (CRAG)** : noter les documents, réécrire si mauvais ;
  - **Self-RAG** : le modèle vérifie sa propre réponse.
- **Dans ce projet = étape 5 (LangGraph) :** `analyse` (routage + filtre) → `retrieve` → `grade` (pertinence, réécriture ≤ 2) → `generate` → `verify` (ancrage, sinon abstention).
- **Le piège :** plus d'appels LLM, donc plus de **latence** et de **coût**, et des boucles à borner. → On mesure le coût **par nœud**.

### 1.4 Long contexte vs RAG (question probable !)
« Mistral Large 4 lit 1 million de tokens : pourquoi ne pas lui donner tout le livre ? »
- **Coût :** un roman ≈ 200 000 tokens. Avec Large 4 (0,70 $/M en entrée), cela fait ≈ **0,14 $ par question**, contre ≈ **0,0004 $** avec notre RAG : environ **350× plus cher**. *(Calcul d'ordre de grandeur, à revérifier avec les tokens exacts.)*
- **Latence :** lire 200 000 tokens prend du temps.
- **Citations et vérifiabilité :** le RAG pointe le passage exact.
- **Échelle :** une maison d'édition a des **milliers** de documents, pas un seul.
- **Droits d'accès :** on ne peut pas mettre dans le contexte des documents que l'utilisateur n'a pas le droit de voir.

### 1.5 ÉVALUATION (le cœur de ce projet)
- jeu d'évaluation **relu à la main**, split dev/test ;
- métriques séparées pour la **recherche** (recall@k, MRR) et la **réponse** (exact, ancré, refus) ;
- LLM-juge **calibré** contre des annotations humaines ;
- IC 95 % (bootstrap), coût et latence ;
- **remplacer le juge cher** par un petit modèle fine-tuné (étape 6).

---

## 2. Les problèmes de PRODUCTION (au-delà du prototype)

| # | Famille | Exemples | Ce projet |
|---|---|---|---|
| 1 | **Évaluation & monitoring** | sans mesure, on ne sait pas si c'est la recherche ou la génération qui échoue | ✅ **cœur du projet** |
| 2 | **Qualité : hallucination, ancrage** | réponses inventées, citations fausses | ✅ métrique « ancré », nœud verify, refus |
| 3 | **Coût** | appels LLM, infra, mais surtout **les personnes** (MLE, DevOps, data) | ✅ coût réel par requête, cache, plafond, juge SLM |
| 4 | **Fraîcheur des données** | documents qui changent chaque jour : indexation incrémentale, suppressions, versions | ❌ corpus figé → « étape suivante » |
| 5 | **Droits d'accès** | un utilisateur ne doit pas retrouver un document qu'il n'a pas le droit de lire | ❌ → idée : stocker les **groupes autorisés dans le payload Qdrant** et filtrer par utilisateur (permissions SharePoint via Microsoft Graph) |
| 6 | **Conformité (RGPD)** | droit à l'effacement, journal d'audit, données personnelles | ❌ → supprimer les points par `doc_id` dans Qdrant ; logs des requêtes |
| 7 | **Sécurité** | **injection de prompt cachée dans un document**, fuite de données | ❌ à citer |
| 8 | **Parsing des documents** | PDF, tableaux, scans, mise en page : « garbage in, garbage out » | ⚠️ partiel (nettoyage Gutenberg) |
| 9 | **Latence & montée en charge** | HNSW, quantization, cache, file d'attente | ⚠️ latence mesurée, pas de charge |
| 10 | **Droit d'auteur & licences** | sensible pour un éditeur | ✅ domaine public uniquement |

**Message clé :** un RAG en production, c'est **10 % de modèle et 90 % de données, de mesure et d'exploitation**. Ce projet traite à fond la partie **mesure** (1, 2, 3), qui conditionne tout le reste, et je sais nommer le reste (4–9) comme **étapes suivantes**.

---

## 3. Réponses modèles

**« Vous connaissez le RAG agentique ? »**
> « Oui : au lieu d'une recherche unique, le LLM **décide** des étapes : router, filtrer, juger la pertinence, reformuler, vérifier l'ancrage. C'est ce que j'ai fait avec LangGraph. Mais chaque nœud ajoute du coût et de la latence, donc je mesure **par nœud**, et je borne les boucles. »

**« Et les questions multi-hop ? »**
> « C'est un type de question que je mesure à part. Une recherche unique ramène rarement deux passages éloignés. Les solutions : décomposer en sous-questions, chercher de façon itérative, ou un graphe d'entités. Dans mon graphe, la boucle grade/rewrite joue ce rôle. »

**« Pourquoi du RAG si les modèles lisent un million de tokens ? »**
> « Coût, latence, citations, échelle et droits d'accès. Mettre un roman entier dans le contexte coûte environ 350 fois plus cher par question que mon RAG. Et on ne peut pas mettre dans le contexte des documents que l'utilisateur n'a pas le droit de voir. »

**« Qu'est-ce qui manque pour la production ? »**
> « Mon projet traite la **mesure**, parce que c'est elle qui dit où agir. Pour la production chez Hachette, il faudrait : l'**indexation incrémentale** des documents SharePoint, les **droits d'accès** répliqués dans les métadonnées Qdrant, l'**effacement RGPD** par document, des **logs d'audit**, et une protection contre l'**injection de prompt** dans les documents. »
