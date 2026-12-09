# Projet « Agent voyage » — apprendre LangGraph / LangChain par la pratique

> Fichier de passation pour une **nouvelle session Claude Code**. Tout le contexte nécessaire est ici : la nouvelle session n'a pas accès à la conversation qui l'a produit.

---

## 0. Contexte (à lire en premier)

- L'utilisateur prépare un entretien pour le poste **« Ingénieur IA Générative » chez Hachette Livre** (Vanves), **lundi 14/12/2026 à 15h00**, avec Vincent (Responsable Pôle R&D Numérique) et Elise. L'entretien est **en français** ; l'anglais professionnel est aussi requis.
- L'offre exige **LangChain + LangGraph (requis)**, des **agents IA (mono ou multi-agents, planifiés ou évènementiels)**, **MCP (un plus)**, FastAPI, Docker, Qdrant, fine-tuning LoRA. Elle insiste sur **l'évaluation, la fiabilité et la maîtrise des coûts**.
- L'utilisateur a déjà un projet principal : **RAG fiable** dans `/nfs/scratch/ctluong/rag-qdrant` (GitHub : `nguyennampfiev/rag-fiable`). Voir `PROJET_RAG_fiable.md` et `learn/` dans ce repo. C'est son **histoire principale** pour l'entretien.
- **Ce projet-ci est un bac à sable** pour apprendre vite LangGraph/LangChain sur un cas d'**agent avec outils**, ce que le projet RAG ne couvre pas. L'utilisateur a **peu pratiqué** LangGraph/LangChain. En revanche, il a **déjà beaucoup fait de fine-tuning** : ne pas lui réexpliquer.
- **Lien avec Hachette :** le groupe a une branche **Tourisme** (Guide du Routard). D'où l'outil `search_guide` (étape 4).

---

## 1. Comment travailler avec l'utilisateur (IMPORTANT)

1. **Langue :** répondre en **vietnamien** ; les réponses modèles pour l'entretien en **français**. L'utilisateur écrit souvent en vietnamien sans accents, ou en français approximatif. Corriger son français avec bienveillance quand il s'entraîne.
2. **Demander avant d'agir.** Avant toute action qui **modifie des fichiers, coûte de l'API, utilise le cluster Slurm ou pousse sur GitHub**, dire **quoi, pourquoi, combien**, puis **attendre son accord**. Les explications et réponses aux questions se donnent tout de suite. *(L'utilisateur l'a demandé explicitement ; il a été mécontent quand Claude a agi seul.)*
3. **Rythme « vibe code » mais compris :** Claude écrit le code vite. Après chaque étape : l'utilisateur **lance** lui-même, Claude pose **1 question courte** pour vérifier la compréhension, puis on passe à la suite. Pas de longs cours. L'utilisateur doit pouvoir expliquer chaque ligne en entretien.
4. **Si l'utilisateur dit « từ từ » (attends) ou « dừng » (stop) : s'arrêter immédiatement** et dire l'état exact.
5. **Commits :** auteur `Tien Nam Nguyen <13266638+nguyennampfiev@users.noreply.github.com>`. **Ne jamais ajouter de ligne « Co-Authored-By: Claude »** ni aucune attribution à Claude. Toujours `git status` puis **ajouter les fichiers par chemin explicite** (jamais `git add -A` : un fichier `:wq` contenant des clés a déjà été commité par erreur une fois).
6. **Honnêteté :** ne jamais inventer de chiffres. Séparer ce qui est **mesuré**, ce qui est **connu** (documentation) et ce qui est **une hypothèse**.
7. Après chaque étape, ajouter les réponses modèles en français dans `learn/ORAL_agent.md` (mots-clés + réponse de 30 s + erreurs de français de l'utilisateur).

---

## 2. Environnement et contraintes

- Serveur Slurm, **pas de démon Docker** (Apptainer disponible). Login node : 78 CPU. Les GPU sont souvent pleins, mais ce projet **n'a pas besoin de GPU**.
- Python via **uv** (`/home/ctluong/.local/bin/uv`), Python 3.11. Cache : `UV_CACHE_DIR=/nfs/scratch/ctluong/.uv-cache`.
- Versions déjà testées (installées dans le venv du projet RAG le 9/12) : `langgraph 1.3.0`, `langchain-core 1.9.2`, `langchain-mistralai 1.2.0`, `langgraph-prebuilt 1.1.3`. **Vérifier les versions installées** et adapter le code à l'API réelle (les API LangChain/LangGraph changent souvent).
- **LLM : Mistral**, clé `MISTRAL_API_KEY` (copier depuis `/nfs/scratch/ctluong/rag-qdrant/.env` dans un `.env` local, **jamais commité**, avec un `.env.example`).
  - Modèle **épinglé** : `mistral-small-2603` (Small 4), prix **0,15 $ / 0,60 $ par M tokens** (in/out), tool calling OK.
  - **Ne jamais utiliser `-latest`** : `mistral-large-latest` est devenu un modèle à raisonnement (blocs `thinking`). `mistral-large-2512` et `medium-3-5` sont **dépréciés** depuis le 31/10/2026.
  - Si un juge plus fort est nécessaire : `mistral-large-4-0` (0,70 $ / 2,10 $), `reasoning_effort="low"`, `max_tokens` ≥ 4000, sinon il épuise le budget en réflexion et renvoie un texte vide.
- **Budget :** la clé Mistral a un plafond de 10 €/mois, partagé avec le projet RAG (≈ 0,12 $ dépensés au 9/12). Viser **< 0,50 $ pour tout ce projet**. Enregistrer tokens et coût de chaque appel (`usage_metadata`) et **refuser de continuer au-delà d'un budget** (variable d'environnement).
- **GitHub :** jeton de push dans `.env` du projet RAG sous `GIT_FULL` (le jeton `GIT` n'a pas les droits). Le jeton ne peut **pas créer de dépôt** : l'utilisateur doit le créer lui-même s'il veut un repo séparé. Ne jamais écrire le jeton dans `.git/config` ou dans une URL ; passer par un `GIT_ASKPASS` temporaire.
- Emplacement suggéré : un nouveau dossier, par ex. `/nfs/scratch/ctluong/agent-voyage/` (**demander à l'utilisateur**).

---

## 3. Le produit

Un assistant qui aide à organiser un trajet en France :

> **Utilisateur :** « Je veux aller de Paris à Lyon vendredi, budget 60 €, et une idée de visite. »
> **Agent :** cherche les trains et les bus, compare, respecte le budget, propose 2–3 options avec les horaires, demande **confirmation** avant de réserver, et (étape 4) suggère une visite à partir d'un guide.

```
            ┌───────────────┐   appels d'outils   ┌─────────────────────────────────────┐
question ─► │ AGENT (Mistral │ ──────────────────► │ search_trains(origine, dest, date)  │  données simulées
            │ via LangChain) │ ◄────────────────── │ search_buses(origine, dest, date)   │  données simulées
            └───────────────┘   résultats          │ book(option_id)  ⏸ interrupt()      │  confirmation humaine
                    │  (boucle jusqu'à avoir assez) │ search_guide(ville, question)       │  RAG (étape 4)
                    ▼                               └─────────────────────────────────────┘
            réponse + options + coût de la conversation
```

### Données simulées (mock), déterministes
- 6–8 villes : Paris, Lyon, Marseille, Bordeaux, Lille, Nantes, Strasbourg.
- Générées avec une **seed fixe** à partir de (origine, destination, date) : 3–6 trains et 2–4 bus par jour, avec horaire, durée, prix, places restantes. Le train est plus rapide et plus cher, le bus lent et bon marché ; le vendredi est plus cher.
- Quelques cas pièges : un trajet **complet** (0 place), un trajet **sans bus**, un prix **juste au-dessus** du budget.
- Les outils renvoient du JSON avec un **docstring clair** : c'est la description que lit le LLM pour décider quand appeler l'outil.

---

## 4. Étapes (chacune = un concept LangGraph, chacune avec un critère « fini »)

| # | Construire | Concept appris | Fini quand |
|---|---|---|---|
| 1 | Agent **préconstruit** (`create_react_agent` ou l'équivalent dans la version installée) + `search_trains`, `search_buses` | **tool calling**, boucle **ReAct** | une question Paris→Lyon donne des options correctes ; on voit les appels d'outils dans la trace |
| 2 | **Réécrire la même boucle à la main** : `StateGraph`, nœud `agent`, `ToolNode`, arête conditionnelle (`tools_condition`) | ce qu'il y a **dans** l'agent préconstruit (question d'entretien fréquente) | même comportement qu'en 1, et l'utilisateur sait expliquer chaque arête |
| 3 | `book()` avec **`interrupt()`** (confirmation humaine) + **`MemorySaver`** par `thread_id` | human-in-the-loop, checkpointer, multi-tours | « et si on partait samedi ? » utilise le contexte ; la réservation attend un « oui » |
| 4 | **Multi-agents** : un **superviseur** route vers un « agent transport » et un « agent guide ». `search_guide` = RAG sur un petit corpus de guides (Wikivoyage FR, **CC BY-SA : citer la source**), via Qdrant (`scripts/qdrant_start.sh` du projet RAG) | supervisor, sous-graphes, RAG comme **outil** | une question mixte (trajet + visite) passe par les deux agents |
| 5 | **Évaluation** : 10 scénarios écrits à la main avec la sortie attendue | évaluer un agent | rapport : bons outils appelés ?, budget respecté ?, tâche réussie ?, coût et latence par conversation |
| bonus | Exposer les outils par un **serveur MCP** ; une petite API **FastAPI** | MCP (un plus dans l'offre) | un client MCP voit et appelle les outils |

**Timebox :** environ **1 à 1,5 jour**. Le projet RAG reste prioritaire pour l'entretien.

---

## 5. Questions d'entretien à préparer avec ce projet (→ `learn/ORAL_agent.md`)

- *« Qu'est-ce qu'un agent ? Différence avec une chaîne ? »* : le LLM **décide** des étapes (quels outils, quand s'arrêter).
- *« Comment le LLM choisit-il un outil ? »* : nom, docstring et schéma des arguments envoyés au modèle ; le modèle renvoie un `tool_call`.
- *« Qu'y a-t-il dans `create_react_agent` ? »* : un nœud agent, un `ToolNode` et une arête conditionnelle, qui bouclent tant qu'il y a des `tool_calls` (étape 2).
- *« Comment éviter les boucles infinies et les coûts qui explosent ? »* : `recursion_limit`, compteur dans l'état, budget, coût mesuré par conversation.
- *« Human-in-the-loop ? »* : `interrupt()` avant une action irréversible (réserver, envoyer un mail) ; l'état est sauvegardé par le checkpointer.
- *« Mono- vs multi-agents ? LangGraph vs CrewAI ? »* : multi-agents seulement si les rôles sont vraiment distincts (sinon coût et latence pour rien). CrewAI : haut niveau, par rôles ; LangGraph : contrôle explicite.
- *« Agents planifiés ou évènementiels ? »* (mot de l'offre) : planifié = cron ; évènementiel = déclenché par un événement, par ex. **notification Microsoft Graph** (nouveau mail Outlook, fichier SharePoint modifié) → l'agent traite.
- *« Comment évaluez-vous un agent ? »* : scénarios, appels d'outils attendus, respect des contraintes, coût et latence (étape 5).
- *« Pourquoi un agent de voyage ? »* : bac à sable pour apprendre les agents ; lien avec Hachette Tourisme (Guide du Routard) via `search_guide`.

---

## 6. Instructions pour Claude Code (nouvelle session)

> Read this whole file first. Then ask the user, in Vietnamese, where to create the project folder, and confirm the plan before writing anything. Build step by step (section 4); before each step, say what you will change, the expected API cost, and wait for approval. Check the installed library versions and adapt the code. Pin `mistral-small-2603`, log tokens/cost per call, enforce a budget. Use deterministic mock data. Never commit secrets; never add Claude attribution to commits; add files by explicit path. After each step, have the user run it, ask one short question to check understanding, and append the French model answers to `learn/ORAL_agent.md`.
