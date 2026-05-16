"""
Multi-Agent Research Assistant
Groq (llama-3.3-70b) + Tavily + LangGraph
"""
from dotenv import load_dotenv
load_dotenv()
import os
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from tavily import TavilyClient
import operator

# ─── CONFIG ────────────────────────────────────────────────────────────────────
GROQ_API_KEY   = os.environ.get("GROQ_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

llm    = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY, temperature=0.3)
tavily = TavilyClient(api_key=TAVILY_API_KEY)

# ─── STATE ─────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    question:       str
    search_queries: list[str]
    search_results: list[str]
    critique:       str
    final_answer:   str
    iteration:      int

# ─── AGENTS ────────────────────────────────────────────────────────────────────

def planner_agent(state: AgentState) -> AgentState:
    """Soruyu analiz eder, arama sorguları üretir."""
    print("\n🧠 [PLANNER] Araştırma planı hazırlanıyor...")

    prompt = f"""Sen bir araştırma planlayıcısısın.
Kullanıcı sorusu: "{state['question']}"

Bu soruyu kapsamlı biçimde araştırmak için 3 farklı arama sorgusu üret.
Sadece sorguları yaz, her biri ayrı satırda, numara veya işaret olmadan."""

    response = llm.invoke(prompt)
    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()][:3]

    print(f"   Üretilen sorgular: {queries}")
    return {**state, "search_queries": queries, "iteration": state.get("iteration", 0)}


def search_agent(state: AgentState) -> AgentState:
    """Her sorgu için Tavily'de arama yapar."""
    print("\n🔍 [SEARCH] Web araması yapılıyor...")

    results = []
    for query in state["search_queries"]:
        try:
            r = tavily.search(query=query, max_results=2)
            for item in r.get("results", []):
                snippet = f"[{item['title']}]\n{item['content'][:400]}"
                results.append(snippet)
                print(f"   ✓ {item['title'][:60]}...")
        except Exception as e:
            print(f"   ✗ Arama hatası: {e}")

    return {**state, "search_results": results}


def critic_agent(state: AgentState) -> AgentState:
    """Bulunan bilgilerin yeterliliğini değerlendirir."""
    print("\n🔎 [CRITIC] Bilgiler değerlendiriliyor...")

    results_text = "\n\n".join(state["search_results"])
    prompt = f"""Sen eleştirel bir değerlendiricisin.

Kullanıcı sorusu: "{state['question']}"

Bulunan bilgiler:
{results_text[:2000]}

Kısa değerlendirme yap (2-3 cümle):
1. Bu bilgiler soruyu cevaplamak için yeterli mi?
2. Eksik olan önemli bir bilgi var mı?
3. Genel kalite: YETERLİ veya YETERSİZ"""

    response = llm.invoke(prompt)
    print(f"   {response.content[:100]}...")
    return {**state, "critique": response.content}


def writer_agent(state: AgentState) -> AgentState:
    """Toplanan tüm bilgileri kullanarak final cevabı yazar."""
    print("\n✍️  [WRITER] Final cevap hazırlanıyor...")

    results_text = "\n\n".join(state["search_results"])
    prompt = f"""Sen bir uzman araştırma yazarısın.

Kullanıcı sorusu: "{state['question']}"

Araştırma bulguları:
{results_text[:3000]}

Eleştirmen notu: {state['critique']}

Şimdi bu soruyu kapsamlı, akıcı ve Türkçe olarak cevapla.
- Madde madde veya paragraf paragraf yaz
- Somut bilgiler ver
- Kaynakları doğrudan belirtme ama bilgileri sentezle
- Sonunda kısa bir özet ekle"""

    response = llm.invoke(prompt)
    return {**state, "final_answer": response.content}


# ─── GRAPH ─────────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)

    g.add_node("planner", planner_agent)
    g.add_node("search",  search_agent)
    g.add_node("critic",  critic_agent)
    g.add_node("writer",  writer_agent)

    g.set_entry_point("planner")
    g.add_edge("planner", "search")
    g.add_edge("search",  "critic")
    g.add_edge("critic",  "writer")
    g.add_edge("writer",  END)

    return g.compile()


# ─── MAIN ──────────────────────────────────────────────────────────────────────

def run(question: str):
    if not GROQ_API_KEY or not TAVILY_API_KEY:
        print("❌ Hata: GROQ_API_KEY ve TAVILY_API_KEY environment variable olarak set edilmeli!")
        return

    print(f"\n{'='*60}")
    print(f"❓ Soru: {question}")
    print(f"{'='*60}")

    graph = build_graph()
    result = graph.invoke({
        "question":       question,
        "search_queries": [],
        "search_results": [],
        "critique":       "",
        "final_answer":   "",
        "iteration":      0,
    })

    print(f"\n{'='*60}")
    print("📋 FINAL CEVAP:")
    print(f"{'='*60}")
    print(result["final_answer"])
    print(f"{'='*60}\n")
    return result["final_answer"]


if __name__ == "__main__":
    soru = input("Araştırma sorunuzu girin: ")
    run(soru)
