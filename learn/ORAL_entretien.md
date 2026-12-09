# Préparation orale — entretien Hachette (lun. 14/12, 15h, Vanves)

> Comment l'utiliser : lire chaque réponse **à voix haute**, 2–3 fois, puis la redire **sans regarder** en gardant seulement les **mots-clés**. Viser 30 secondes par réponse.
> Les chiffres cités viennent des scripts du repo (jamais inventés).

---

## A. Questions de fond (quiz J1)

### A1. « Expliquez-moi l'architecture d'un RAG. »
**Mots-clés :** hors ligne / en ligne · chunks · embeddings · Qdrant · recherche · génération · citations · maillon critique = recherche

> « Un RAG a deux parties. **Hors ligne**, on prépare les données : on nettoie, on découpe en chunks, on calcule les embeddings et on les indexe dans Qdrant. **En ligne**, pour chaque question, on **recherche** les chunks les plus proches, puis un **LLM génère** la réponse à partir de ces chunks, avec des citations. Le maillon critique, c'est la **recherche** : si le bon passage n'est pas dans le top-5, même le meilleur LLM ne peut que refuser… ou inventer. »

*Mes erreurs à éviter :* « **la** première partie » (féminin) · « l'étape la plus importante, c'est… » · ne pas oublier la **génération** (le G de RAG).

### A2. « Pourquoi des chunks de 500 tokens ? »
**Mots-clés :** e5 tronque à 512 · silencieusement · jamais encodée · introuvable · vecteurs dilués · coût

> « 500 tokens, ce n'est pas arbitraire : le modèle d'embedding e5 **tronque à 512 tokens**. Avec des chunks de 1000, la deuxième moitié ne serait **jamais encodée**, sans aucune erreur, mais elle serait quand même envoyée au LLM. Une réponse dans cette moitié deviendrait **introuvable**. Et des chunks plus gros donnent aussi des vecteurs plus « dilués » et un coût plus élevé. »

*Mes erreurs à éviter :* « des chunks **de mille tokens** » · « **donc** la recherche est **moins précise** ».

### A2b. « Pourquoi 500 et pas 400 ? »
**Mots-clés :** baseline = maximum e5 · ça dépend DE QUOI (modèle, type de question, coût) · mesurer sur **dev** · test une seule fois · fuite

> « 500, c'est la baseline : le maximum que permet e5. La bonne taille **dépend** des questions : les faits précis préfèrent des petits chunks, les résumés des gros. Elle dépend aussi du **coût**, puisqu'on envoie cinq chunks au LLM. Donc je ne la choisis pas a priori : je **mesure** plusieurs tailles sur le jeu **dev**, et je ne rapporte le résultat sur **test** qu'une seule fois, pour éviter toute fuite. »

*Mes erreurs à éviter :* « ça dépend » **tout seul** est faible → dire de quoi · « **répondre** » · « **valider** » · « **et** » (pas « and »).

### A2c. « Pourquoi ne pas réduire le coût avec un top-3 ? » / « Pourquoi un reranker ? »
**Mots-clés :** top-3 perd du recall (0,32 → 0,25) · coût négligeable ici (0,0004 $) · vrai problème = recall · recall@20 = 0,55 · trouvés mais mal classés · chercher 20, reclasser, garder 5

> « On peut réduire le coût avec un top-3, mais on perd du recall : chez moi, de 0,32 à 0,25. Pour ce projet le coût est négligeable, 0,0004 $ par question ; le vrai problème, c'est le recall. Et j'ai vu que le recall@20 monte à 0,55 : les bons passages sont trouvés mais **mal classés**. D'où le **reranking** : chercher 20, reclasser, en garder 5. »

*Mes erreurs à éviter :* « **le** coût » (masculin) · « pas vraiment **un** problème ». *(Script : `eval/experiments/recall_at_k.py`, brouillons n=60.)*

### A3. « Pourquoi la recherche dense échoue sur « que se passe-t-il au chapitre 12 ? » »
**Mots-clés :** métadonnées ≠ texte encodé · question sans contenu sémantique · v2 contexte dans le texte · filtre Qdrant · structuré → filtre

> « Le numéro de chapitre est dans les **métadonnées** du chunk, pas dans le **texte encodé** : le vecteur ne sait pas qu'il appartient au chapitre 12. Et la question n'a presque aucun contenu sémantique, donc elle ressemble à n'importe quel passage. Deux corrections : ajouter « titre / chapitre » **dans le texte avant l'embedding** (c'est ma v2), et surtout, dans LangGraph, **extraire** le chapitre de la question pour en faire un **filtre Qdrant**. Une information structurée se traite avec un filtre, pas avec de la similarité. »

*Mes erreurs à éviter :* « **à partir de** la question » · « **malheureusement** » · « **donc** » (pas « done ») · « **corriger** » (pas « fixer », anglicisme) · « **la façon dont** on encode ».

### A3b. « Pourquoi les préfixes « query: » / « passage: » ? »
**Mots-clés :** entraînement asymétrique · rôle du texte · silencieusement · mesuré 0,38 / 0,30 / 0,20 · petit échantillon

> « e5 est entraîné de façon **asymétrique** : des questions courtes préfixées « query: » et des passages préfixés « passage: ». Le préfixe indique le **rôle** du texte. Sans lui, rien ne plante, mais la qualité baisse **silencieusement**. Je l'ai vérifié : sur 40 questions, recall@5 passe de 0,38 avec le bon préfixe à 0,30 sans, et 0,20 avec le mauvais. C'est un petit échantillon, mais la direction est celle annoncée par la documentation. »

*(Script : `eval/experiments/prefix_e5.py`.)*

### A4. « Un score de 0,82 prouve-t-il que la réponse est dans le corpus ? »
**Mots-clés :** relatif, pas une probabilité · e5 : 0,75–0,90 pour tout · hors corpus 0,82 vs 0,855 · aucun seuil · lire le contenu · nœud verify · refus correct

> « Non. Le score cosinus est **relatif**, pas une probabilité : il dit qu'un passage est plus proche qu'un autre, pas qu'il **contient** la réponse. Avec e5, presque tout tombe entre 0,75 et 0,90. Dans mes tests, une question **sans** réponse dans le corpus obtient 0,82, presque autant qu'une question avec réponse, 0,855. Donc **aucun seuil** ne permet de décider de s'abstenir : il faut **lire le contenu**. C'est le rôle du nœud de vérification, et je mesure le taux de refus correct sur les questions hors corpus. »

*Mes erreurs à éviter :* ce n'est **pas** une question de filtre · « si on **n'**utilise pas » · « par **hasard** ».

### A5. « Pourquoi Qdrant et pas FAISS ? »
**Mots-clés :** bibliothèque vs base de données · payload · filtres pendant la recherche · sparse/hybride BM25 · open source auto-hébergeable = données chez vous · honnêteté : FAISS suffirait en vitesse · pgvector si PostgreSQL existe

> « FAISS est une **bibliothèque** : très rapide, mais seulement des vecteurs. Qdrant est une **base de données** : payload, **filtres pendant la recherche**, vecteurs sparse pour l'**hybride BM25**, API, snapshots. Dans mon projet, j'ai eu besoin des trois : filtre par chapitre, hybride pour les noms propres, et le texte dans le payload pour les citations. Et il est **open source et auto-hébergeable** : pour des documents internes, les données restent chez vous. Honnêtement, à 2 400 vecteurs, FAISS suffirait en vitesse ; je choisis Qdrant pour les **fonctionnalités**. Et si Hachette a déjà PostgreSQL, **pgvector** serait une option sérieuse. »

---

## B. Anecdotes du projet (montrent la démarche : observer → mesurer → décider)

### B1. Droit d'auteur
> « J'ai choisi uniquement des œuvres du **domaine public** : pour un éditeur, le respect du droit d'auteur n'est pas un détail technique. »

### B2. Chunks coupés au milieu d'un mot
> « J'ai remarqué que **21 %** des chunks se terminaient au milieu d'un mot, parce que le découpage suit les sous-tokens du modèle. J'ai mesuré l'impact : faible, grâce au chevauchement de 50 tokens. Et j'ai choisi de ne pas modifier les frontières, pour garder la **vérité terrain de l'évaluation stable** entre les versions. »

### B3. Le modèle connaît déjà les classiques
> « Sur des classiques, le modèle connaît souvent la réponse **sans** le contexte. C'est pour ça que je mesure **séparément** l'exactitude et l'ancrage dans les sources : sur des documents internes, la mémoire du modèle ne sauve rien. »

### B4. Ne jamais utiliser « -latest »
> « L'alias `mistral-large-latest` a changé de modèle — il est devenu un modèle à raisonnement. Si ça arrive entre deux versions de l'ablation, on compare deux modèles différents sans le savoir. Donc j'**épingle les versions**. »

### B5. Le juge plus cher que le générateur
> « Le juge, Mistral Large 4, coûte environ **7 fois** plus par question que la génération, parce qu'il « réfléchit » environ 1000 tokens, facturés. C'est exactement ce qui motive l'étape 6 : remplacer ce juge par un **petit modèle fine-tuné**. »

### B6. Contrôle des coûts
> « Chaque clé a un **plafond de dépense** et une date d'expiration, chaque requête enregistre son **coût réel**, il y a un **cache** pour ne jamais repayer une expérience, et un **garde-fou** dans le code qui coupe au-delà d'un budget. »

### B7. Secrets
> « GitHub push protection a bloqué un commit contenant une clé ; j'ai ajouté un **hook pre-commit** pour l'empêcher en amont. »

### B8. Le contexte dans les chunks : un compromis, et une hypothèse fausse
> « La version contextuelle a triplé le recall sur les questions par chapitre, 0,20 → 0,60, mais l'a **dégradé** sur les questions factuelles, 0,38 → 0,28. Ma première hypothèse, la troncature, était **fausse** : j'ai vérifié, les preuves perdues étaient en début de chunk. L'hypothèse restante : le titre dans chaque chunk **domine la similarité**. Conclusion : pas de solution unique, d'où un **routage** selon le type de question. »

### B9. Pourquoi 512 tokens ?
> « 512 est une limite **architecturale** du modèle : la table des positions n'a que 514 entrées. Avec bge-m3, ce serait 8192. Mais une limite plus haute ne veut pas dire des chunks plus longs : on perd en précision. »

---

## C. Questions de Vincent (cf. PROJET_RAG_fiable.md §4)

### C1. « Pourquoi ces choix ? »
> « Chaque changement part d'un **type d'erreur que j'ai compté**, pas d'une mode. »

### C2. Application chez Hachette
> « Le même protocole s'applique à des documents internes, par exemple SharePoint via Microsoft Graph : on construit d'abord un petit jeu d'évaluation **avec les métiers**, puis on itère. »

### C3. HAMI
> « Le problème que vous décrivez, vérifier la qualité de ce qui est généré, c'est exactement ce que mesure le **nœud de vérification**, et le juge SLM rend cette vérification assez bon marché pour être **systématique**. »

---

*(À compléter au fil des quiz.)*
