from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain.agents import create_agent


@tool
def rag_search_opt(query: str) -> str:
    """Interroge la base documentaire et retourne les passages pertinents."""
    # Réponse statique simulant le résultat d'une vraie recherche RAG.
    results = (
        "Le personnage principale est un jeune homme nommé Jack, "
        "qui découvre un ancien artefact magique. "
        "Cet artefact lui confère des pouvoirs extraordinaires mais attire également "
        "des ennemis redoutables. Jack devra apprendre à maîtriser ses nouveaux pouvoirs "
        "tout en protégeant ses proches."
    )
    return results


# Instanciation du modèle local servi par Ollama (température nulle pour des
# réponses déterministes — pratique pour reproduire les exécutions dans Studio).
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Construction de l'agent : un LLM + une boîte à outils + une consigne système.
# Le helper create_agent assemble pour nous la boucle ReAct (model ⇄ tools).
agent = create_agent(
    model=llm,
    tools=[rag_search_opt],
    system_prompt=(
        "Tu es un assistant spécialisé dans l'analyse de texte. "
        "Utilise l'outil rag_search_opt pour répondre aux questions en te basant sur le texte. "
        "Réponds de manière précise et cite les informations du contexte."
    )
)
