# nl-pilot-mcp — piloter des outils logiciels en langage naturel (agent + MCP)

Utiliser un logiciel, c'est en général connaître son interface : les menus, la syntaxe, les paramètres. **nl-pilot** supprime cette étape. C'est un agent conversationnel qui exécute des actions métier à partir d'une instruction en français. Il fonctionne dans un environnement où plusieurs outils cohabitent.

Il est testé sur deux familles d'outils :
- **les classeurs Excel**, via openpyxl ;
- **un réseau professionnel simulé**, de type LinkedIn. C'est un bac à sable en mémoire : aucun compte réel n'est utilisé.

```
 Utilisateur ──▶ ① Interprétation ──────────────▶ ② Médiation MCP ──▶ ③ Environnement d'outils
                 intention / rejet hors périmètre     serveur MCP (stdio)   Excel (openpyxl)
                 sélection d'outils hybride           catalogue déclaratif  réseau pro simulé
                 planification ReWOO                  ajout d'outil sans    ...
                 état du dialogue multi-tours         toucher au dialogue
                 génération de la réponse
                        │
                 Transactions : validation des paramètres · confirmation des effets de bord
                                idempotence · compensation (saga) · annulation
                 AgentOps     : traces de bout en bout · tokens · latence · taux d'échec · rejeu
```

## Ce qui est implémenté

| Brique | Fichier | Détail |
|---|---|---|
| Détection d'intention + **rejet** | `nlpilot/interpret/intent.py` | Repère les méta-intentions (oui, non, annule, aide) et le domaine visé. Une demande hors périmètre est **rejetée** au lieu de produire une action fausse. Mode LLM optionnel. |
| **Planification ReWOO** | `nlpilot/interpret/planner.py` | Le plan complet est écrit d'avance, avec des références `#E1.results.0.id` entre étapes. Le worker exécute sans rappeler le LLM, puis un solver rédige la réponse. Le planificateur à règles sert quand aucun LLM n'est configuré. |
| **Sélection d'outils hybride** | `nlpilot/selection.py` | 1) similarité sémantique (TF-IDF mots + n-grammes, ou embeddings) ; 2) **expansion par graphe** (networkx) des voisins des meilleurs outils ; 3) **reranking par LLM**. |
| État du dialogue | `nlpilot/interpret/state.py` | Mémoire des slots (dernier fichier, derniers profils, dernier brouillon), historique, plan en attente, pile d'annulation. |
| **Transactions** | `nlpilot/transactions.py` | Validation des paramètres (types, obligatoires, choix) **avant** exécution, confirmation des actions à effet de bord, idempotence (clé de hachage par session), **compensation saga** si un plan échoue en cours de route, commande « annule ». |
| **Serveur MCP** | `nlpilot/mcp_server.py`, `nlpilot/mediator.py` | Le catalogue est exposé via Model Context Protocol (stdio). L'agent peut appeler les outils via MCP, comme un client externe. Ajouter un outil = déclarer une `ToolSpec`. |
| **AgentOps** | `nlpilot/agentops.py` | Spans `turn → intent → plan → tool → answer`. Mesure des tokens, de la latence et du taux d'échec par outil, export JSONL et **rejeu de session**. |
| **Évaluation** | `eval/` | 24 scénarios multi-tours. Mesures : taux de réussite, précision de la sélection d'outils, précision et rappel du rejet, **robustesse au bruit** (fautes de frappe), feuille d'**annotation** CSV. |
| Adaptation du modèle | `finetune/` | Export d'un jeu SFT (instruction → plan) et script **LoRA** (exploration, nécessite un GPU). |

## Démarrage

```bash
pip install -e .
python -m nlpilot.cli --workdir examples              # hors ligne (interprétation à règles)
python -m nlpilot.cli --workdir examples --mcp        # outils appelés via le serveur MCP
python -m nlpilot.cli --workdir examples --model qwen2.5:7b   # LLM local via Ollama (API compatible OpenAI)
```

```
> Quelle est la moyenne de la colonne Prix dans ventes.xlsx pour Region = Nord ?
[done] La moyenne de la colonne Prix (lignes où Region = Nord) vaut 7.5.
> Ajoute une colonne Total = Prix * Quantite
[needs_confirmation] Ce plan modifie des données (excel_add_formula_column) ... Confirmez-vous ? (oui / non)
> oui
[done] Colonne Total ajoutée (colonne E).
> annule
[done] J'ai annulé la dernière action (excel_restore_snapshot).
> Cherche des data scientists à Lyon et envoie un message : Bonjour, je cherche un stage en IA.
[needs_confirmation] Ce plan modifie des données (li_send_message) ...
> Quelle est la météo à Paris demain ?
[rejected] Cette demande sort de mon périmètre ...
```

## Tests et évaluation

```bash
pytest -q                      # 12 tests, dont un test de bout en bout à travers le serveur MCP
python -m eval.run_eval        # rapport JSON + eval/annotations.csv
```

Résultats actuels avec l'interprétation à règles, sans LLM :
- **100 %** de réussite sur les 24 scénarios propres ;
- **≈ 82 %** de réussite sur les mêmes scénarios avec des fautes de frappe aléatoires (10 tirages).

Ces scénarios ont été écrits en même temps que les règles. Il faut donc lire ces chiffres comme un test de non-régression, pas comme une mesure de généralisation. Pour comparer un LLM à ces règles, lancez `--model`.

## Ajouter un outil

```python
ToolSpec("excel_pivot", "Créer un tableau croisé", [Param("file", "str"), ...], fn, family="excel",
         side_effect=True, compensate="excel_restore_snapshot", tags=["pivot"], related=["excel_aggregate"])
```

L'outil est alors exposé par le serveur MCP, indexé par la sélection hybride et branché sur le graphe de relations. La logique de dialogue ne change pas.
