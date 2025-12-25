from typing import TypedDict, List, Dict
import requests
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import os
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    github_username: str
    repos: List[Dict]
    analysis: Dict
    experience_summary: str



def fetch_repos(state: AgentState):
    username = state["github_username"]
    url = f"https://api.github.com/users/{username}/repos"
    repos = requests.get(url).json()

    return { "repos": repos }




os.environ["OPENAI_API_KEY"] = "OPENAI_API_KEY"

llm = ChatOpenAI(model="gpt-4o-mini")

analysis_prompt = ChatPromptTemplate.from_template("""
You are a technical recruiter.

Analyze the following GitHub repositories and infer:
- Core technologies
- Level of experience
- Types of projects
- Ownership vs contribution
- Seniority level

Repositories:
{repos}
""")

def analyze_repos(state: AgentState):
    response = llm.invoke(
        analysis_prompt.format(repos=state["repos"])
    )

    return { "analysis": response.content }

experience_prompt = ChatPromptTemplate.from_template("""
Based on the analysis below, write a professional
"Work Experience" section for a resume.

Use bullet points.
Be concise and realistic.
Avoid exaggeration.

Analysis:
{analysis}
""")

def generate_experience(state: AgentState):
    response = llm.invoke(
        experience_prompt.format(analysis=state["analysis"])
    )

    return { "experience_summary": response.content }




graph = StateGraph(AgentState)

graph.add_node("fetch_repos", fetch_repos)
graph.add_node("analyze_repos", analyze_repos)
graph.add_node("generate_experience", generate_experience)

graph.set_entry_point("fetch_repos")

graph.add_edge("fetch_repos", "analyze_repos")
graph.add_edge("analyze_repos", "generate_experience")

app = graph.compile()


result = app.invoke({
    "github_username": "sidhunavroop"
})

print(result["experience_summary"])
