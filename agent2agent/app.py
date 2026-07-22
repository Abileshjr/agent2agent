from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
import os
import json

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)
# STATE
class AgentState(TypedDict):
    user_input: str
    messages: List[str]
    research: str
    final_answer: str
# PLANNER AGENT
def planner_node(state: AgentState):

    print("\nPlanner Agent Started\n")

    prompt = f"""
You are a Planner Agent.

Your job is NOT to answer the user's question.

Instead, generate a research task for another AI agent.

User Question:
{state["user_input"]}

Respond ONLY with the research task.
"""

    response = llm.invoke(prompt)

    planner_task = response.content

    print(planner_task)

    return {
        "messages": state["messages"] + [planner_task]
    }
# RESEARCH AGENT
def researcher_node(state: AgentState):

    print("\nResearch Agent Started\n")

    task = state["messages"][-1]

    prompt = f"""
You are a Research Agent.

Complete the following task.

Task:
{task}
"""

    response = llm.invoke(prompt)

    return {
        "research": response.content,
        "messages": state["messages"] + [response.content]
    }
# FINAL AGENT
def final_node(state: AgentState):

    print("\nFinal Agent Started\n")

    prompt = f"""
Create a final answer for the user using this research.

Research:

{state["research"]}
"""

    response = llm.invoke(prompt)

    return {
        "final_answer": response.content
    }
# GRAPH
workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("final", final_node)

workflow.set_entry_point("planner")

workflow.add_edge("planner", "researcher")
workflow.add_edge("researcher", "final")
workflow.add_edge("final", END)

graph = workflow.compile() 
# INPUT
user_question = input("Enter your question: ")

initial_state = {
    "user_input": user_question,
    "messages": [],
    "research": "",
    "final_answer": ""
}
# RUN
result = graph.invoke(initial_state)

print("\n")
print("=" * 60)
print(result["final_answer"])
print("=" * 60)
# EPISODIC MEMORY
MEMORY_FILE = "episodic_memory.json"


def load_memory():

    if not os.path.exists(MEMORY_FILE):
        return []

    with open(MEMORY_FILE, "r") as file:
        return json.load(file)


def save_memory(user, assistant):

    history = load_memory()

    history.append(
        {
            "user": user,
            "assistant": assistant
        }
    )

    with open(MEMORY_FILE, "w") as file:
        json.dump(history, file, indent=4)


save_memory(
    user_question,
    result["final_answer"]
)




