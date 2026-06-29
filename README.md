# LAB 5 — Prise en main de LangGraph Studio (+ extension Multi-Agents)

> Master BDCC — module *SMA et IAD* — encadrement : **Prof. RETAL SARA**

## Sommaire

1. [Vue d'ensemble](#vue-densemble)
2. [Arborescence du dépôt](#arborescence-du-dépôt)
3. [Mise en place de l'environnement](#mise-en-place-de-lenvironnement)
4. [Volet A — Agent simple instrumenté par Studio](#volet-a--agent-simple-instrumenté-par-studio)
5. [Volet B — Architecture multi-agents hiérarchique](#volet-b--architecture-multi-agents-hiérarchique)
6. [Annexes — Studio en pratique](#annexes--studio-en-pratique)

---

## Vue d'ensemble

Ce rendu fusionne deux travaux pratiques du module dans un seul projet exécutable. Les deux partagent un objectif commun : se servir de **LangGraph Studio** comme outil d'observabilité pour des agents construits avec LangChain.

- **Volet A** : un agent unique branché sur un outil RAG simulé. On l'inspecte node par node depuis l'interface Studio.
- **Volet B** : une petite hiérarchie d'agents (un superviseur + deux exécutants), où chaque sous-agent est exposé comme un outil au superviseur, et tous sont visibles dans le sélecteur de graphes de Studio.

Le LLM utilisé est `llama3.2:3b` servi par **Ollama** en local — aucune clé OpenAI/Anthropic n'est requise pour faire tourner les agents. La clé **LangSmith** sert uniquement au tracing depuis Studio.

---

## Arborescence du dépôt

```
Lab5-LangGraph_Studio/
├── agent_simple.py      # Volet A — agent + outil RAG factice
├── multi_agents.py      # Volet B — main_agent + subagent_1 + subagent_2
├── langgraph.json       # Déclaration des graphes exposés à Studio
├── pyproject.toml       # Manifeste de dépendances (géré par uv)
├── .env.example         # Modèle de variables d'environnement
└── .gitignore
```

---

## Mise en place de l'environnement

### Pré-requis logiciels

| Outil | Version / commande de vérification |
|---|---|
| Python | `python --version` → ≥ 3.10 |
| uv | `uv --version` ([installation](https://docs.astral.sh/uv/)) |
| Ollama | `ollama --version` ([site officiel](https://ollama.com/)) |
| Modèle local | `ollama pull llama3.2:3b` puis `ollama list` |
| LangSmith | compte créé sur https://smith.langchain.com/ |

### Étapes d'installation

```bash
# 1. Copier le modèle d'environnement, puis renseigner la clé LangSmith
cp .env.example .env

# 2. Résoudre et installer les dépendances dans un venv géré par uv
uv sync
```

### Obtention de la clé LangSmith

1. S'authentifier sur <https://smith.langchain.com/> (Google / GitHub / email).
2. Dans **Settings → API Keys**, cliquer sur **Create API Key**.
3. Nommer la clé (p.ex. `tp-langgraph-studio`) puis la copier immédiatement.
4. La coller dans `.env` sous la clé `LANGSMITH_API_KEY` :

   ```
   LANGSMITH_API_KEY=lsv2_pt_xxxxxxxxxxxxxxxxxx
   ```

> Les autres variables (`OPENAI_API_KEY`, `GROQ_API_KEY`, `TAVILY_API_KEY`) sont laissées pour compatibilité mais ne sont pas exploitées dans ce TP.

---

## Volet A — Agent simple instrumenté par Studio

### Concept de l'agent

`agent_simple.py` construit un agent ReAct minimaliste : un LLM local + un seul outil qui simule un appel RAG. Plutôt que de brancher un vrai vector store, l'outil retourne un texte figé — cela suffit pour observer la boucle `model → tools → model` dans Studio.

```python
@tool
def rag_search_opt(query: str) -> str:
    """Recherche des informations dans le texte."""
    return "Le personnage principal est un jeune homme nommé Jack..."

agent = create_agent(
    model=ChatOllama(model="llama3.2:3b", temperature=0),
    tools=[rag_search_opt],
    system_prompt="Tu es un assistant spécialisé dans l'analyse de texte..."
)
```

### Vérification hors-Studio

Avant de lancer Studio, il est utile de s'assurer que l'agent répond bien depuis le shell :

```bash
uv run --active python -c "
from langchain.messages import HumanMessage
from agent_simple import agent
r = agent.invoke({'messages': [HumanMessage(content='Qui est le personnage principal ?')]})
print(r['messages'][-1].content)
"
```

### Fichier de configuration `langgraph.json`

Studio lit cette déclaration pour savoir quels objets Python charger comme graphes :

```json
{
    "graphs": {
        "agent_simple": "./agent_simple.py:agent"
    },
    "env": "./.env",
    "source": {
        "kind": "uv",
        "root": "."
    }
}
```

| Champ | Rôle |
|---|---|
| `graphs` | Dictionnaire `nom_du_graphe → fichier:variable` |
| `env` | Chemin du fichier `.env` à injecter au lancement |
| `source.kind` | Gestionnaire de paquets utilisé (`uv` ici) |
| `source.root` | Racine du projet à charger |

### Lancement de Studio

```bash
uv run --active langgraph dev
```

Deux choses se produisent :
- un serveur local démarre sur **http://127.0.0.1:2024** ;
- l'onglet **https://smith.langchain.com/studio** s'ouvre automatiquement et se connecte au serveur local.

### Ce que l'on observe dans Studio

Le graphe affiché correspond à la boucle ReAct standard :

```
        __start__
            │
            ▼
          model  ◄────┐
            │         │
     ┌──────┴──────┐  │
     │             │  │
   __end__       tools─┘
```

Et l'interface permet de :

- **Graph** — visualiser le graphe et l'état courant à chaque node ;
- **Chat** — discuter avec l'agent et streamer la réponse ;
- **Interrupts** — interrompre à un node précis pour examiner l'état ;
- **Memory** — inspecter la persistance du thread ;
- **Tracing** — dérouler chaque appel LLM / outil avec ses paramètres.

Exemple de trace observée :

> **Utilisateur :** Qui est le personnage principal ?
> **Agent :** *(invoque `rag_search_opt`)* → Le personnage principal est Jack, un jeune homme qui découvre un ancien artefact magique.

---

## Volet B — Architecture multi-agents hiérarchique

### Schéma global

```
                         main_agent
                  (call_subagent_1 / call_subagent_2)
                    │                         │
                    ▼                         ▼
              call_subagent_1           call_subagent_2
                    │                         │
                    ▼                         ▼
               subagent_1                subagent_2
              tools=[square_root]       tools=[square]
```

Le principe : le `main_agent` ne possède aucun outil de calcul direct. Il ne dispose que de deux wrappers `@tool` qui, en interne, instancient un appel complet vers un sous-agent. Chaque sous-agent reste un agent autonome (avec son LLM et son propre outil mathématique). Le LLM principal choisit donc à chaque tour **vers qui router**, sans jamais effectuer le calcul lui-même.

### 1. Outils mathématiques

```python
@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5

@tool
def square(x: float) -> float:
    """Calculate the square of a number"""
    return x ** 2
```

### 2. Sous-agents spécialisés

```python
subagent_1 = create_agent(model=model, tools=[square_root])
subagent_2 = create_agent(model=model, tools=[square])
```

### 3. Wrappers + superviseur

```python
@tool
def call_subagent_1(x: float) -> str:
    """Call subagent 1 in order to calculate the square root of a number"""
    response = subagent_1.invoke({"messages": [HumanMessage(content=f"Calculate the square root of {x}")]})
    return response["messages"][-1].content

main_agent = create_agent(
    model=model,
    tools=[call_subagent_1, call_subagent_2],
    system_prompt="You are a helpful assistant who can call subagents to "
                  "calculate the square root or square of a number.",
)
```

### 4. Exécution en ligne de commande

```bash
uv run --active python multi_agents.py
```

Sortie typique :

```
Q: What is the square root of 456?
R: The square root of 456 is approximately 21.3542.

Q: What is the square of 12?
R: Thank you for the call! I've got the result. The square of 12 is indeed 144.
```

**Lecture du résultat.** Sur la première question, le superviseur identifie qu'il faut une racine et appelle `call_subagent_1` (qui à son tour fait travailler `subagent_1` équipé de `square_root`). Pour la seconde, il bascule sur `call_subagent_2` / `subagent_2` (équipé de `square`). Le `main_agent` se contente de **router puis de reformuler** — le calcul est toujours effectué par un spécialiste.

### 5. Les trois graphes côté Studio

Lorsque `langgraph.json` expose simultanément les trois agents :

```json
{
    "graphs": {
        "agent_simple": "./agent_simple.py:agent",
        "main_agent": "./multi_agents.py:main_agent",
        "subagent_1": "./multi_agents.py:subagent_1",
        "subagent_2": "./multi_agents.py:subagent_2"
    },
    "env": "./.env",
    "source": { "kind": "uv", "root": "." }
}
```

…il suffit de relancer :

```bash
uv run --active langgraph dev
```

Le menu déroulant de Studio (en haut à gauche de l'écran) permet alors de basculer entre `agent_simple`, `main_agent`, `subagent_1` et `subagent_2`. On peut visualiser chacun comme une boucle `__start__ → model ⇄ tools → __end__`, et surtout suivre **la délégation complète** côté `main_agent` : un appel à `tools (call_subagent_1)` apparaît dans la trace, suivi de la réponse renvoyée par le sous-agent.

---

## Annexes — Studio en pratique

- **Pourquoi `--active`** : `uv run --active` force l'exécution dans l'environnement virtuel déjà activé, ce qui évite que `uv` ne recrée un venv parallèle.
- **Couper le serveur** : `Ctrl+C` dans le terminal — Studio détecte la déconnexion et passe en état *disconnected*.
- **Le modèle ne répond pas** : vérifier qu'Ollama tourne (`ollama list`) et que le modèle est bien téléchargé (`ollama pull llama3.2:3b`).
- **Variabilité des réponses** : on garde `temperature=0` pour rendre les démonstrations reproductibles ; la moindre modification d'un prompt système peut suffire à changer le routage choisi par le `main_agent`.
