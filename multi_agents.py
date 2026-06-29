# =============================================================================
# Système multi-agents en LangChain — TP n°8
# -----------------------------------------------------------------------------
# Idée générale : un agent « chef d'orchestre » (main_agent) qui ne sait rien
# calculer par lui-même, mais qui sait à qui déléguer. Deux experts l'entourent :
#   • subagent_1 : sait extraire une racine carrée
#   • subagent_2 : sait élever un nombre au carré
#
# Astuce d'architecture : chaque sous-agent est lui-même un agent LangChain
# complet (LLM + outil dédié), mais on l'emballe dans une simple fonction
# décorée @tool. Vu du main_agent, ce ne sont donc que deux outils ordinaires
# parmi d'autres ; le LLM principal choisit lequel appeler selon la question.
# =============================================================================

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama

# Un seul modèle partagé par les trois agents — Ollama tourne en local et la
# température à 0 évite la variabilité dans les démos.
model = ChatOllama(model="llama3.2:3b", temperature=0)

# -----------------------------------------------------------------------------
# Étape 1 — Outils mathématiques de bas niveau
# -----------------------------------------------------------------------------


@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x**0.5


@tool
def square(x: float) -> float:
    """Calculate the square of a number"""
    return x**2


# -----------------------------------------------------------------------------
# Étape 2 — Sous-agents spécialisés (un outil chacun)
# -----------------------------------------------------------------------------

subagent_1 = create_agent(model=model, tools=[square_root])
subagent_2 = create_agent(model=model, tools=[square])


# -----------------------------------------------------------------------------
# Étape 3 — Wrappers @tool + agent principal
# -----------------------------------------------------------------------------
# Chaque wrapper joue le rôle d'« interface » : il accepte un nombre, formule
# une requête en langage naturel pour le sous-agent concerné, puis renvoie
# uniquement le contenu du dernier message produit.


@tool
def call_subagent_1(x: float) -> str:
    """Call subagent 1 in order to calculate the square root of a number"""
    response = subagent_1.invoke({"messages": [HumanMessage(content=f"Calculate the square root of {x}")]})
    return response["messages"][-1].content


@tool
def call_subagent_2(x: float) -> str:
    """Call subagent 2 in order to calculate the square of a number"""
    response = subagent_2.invoke({"messages": [HumanMessage(content=f"Calculate the square of {x}")]})
    return response["messages"][-1].content


# L'agent principal ne reçoit aucune fonction de calcul directe : il ne peut
# agir que via les deux wrappers ci-dessus. C'est ce qui force la délégation.
main_agent = create_agent(
    model=model,
    tools=[call_subagent_1, call_subagent_2],
    system_prompt=(
        "You are a helpful assistant who can call subagents to calculate "
        "the square root or square of a number. Always give the EXACT "
        "numerical result returned by the subagent."
    ),
)


# -----------------------------------------------------------------------------
# Étape 4 — Démo en ligne de commande
# -----------------------------------------------------------------------------
# On pose deux questions de natures différentes pour vérifier que le routage
# fonctionne dans les deux sens (racine vs carré).

if __name__ == "__main__":
    question_1 = "What is the square root of 456?"
    response_1 = main_agent.invoke({"messages": [HumanMessage(content=question_1)]})
    print(f"Q: {question_1}")
    print(f"R: {response_1['messages'][-1].content}\n")

    question_2 = "What is the square of 12?"
    response_2 = main_agent.invoke({"messages": [HumanMessage(content=question_2)]})
    print(f"Q: {question_2}")
    print(f"R: {response_2['messages'][-1].content}")
