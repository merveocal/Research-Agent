"""
Multi-Agent Research Assistant - Streamlit UI
"""

import streamlit as st
import os
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from tavily import TavilyClient

load_dotenv()

# ─── CONFIG ────────────────────────────────────────────────────────────────────
GROQ_API_KEY   = os.environ.get("GROQ_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .agent-box {
        background: #1e2130;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        border-left: 4px solid #555;
        color: #ccc;
        font-size: 15px;
    }
    .agent-box.active  { border-left-color: #f0a500; color: #fff; }
    .agent-box.done    { border-left-color: #00c853; color: #fff; }
    .agent-box.waiting { border-left-color: #333;    color: #666; }
    .result-box {
        background: #1e2130;
        border-radius: 12px;
        padding: 24px;
        border: 1px solid #2e3250;
        color: #e0e0e0;
        font-size: 15px;
        line-height: 1.7;
    }
    .source-link {
        display: inline-block;
        background: #252840;
        border: 1px solid #3a3f6e;
        border-radius: 8px;
        padding: 8px 14px;
        margin: 6px 6px 6px 0;
        color: #7eb3ff !important;
        text-decoration: none;
        font-size: 13px;
        transition: background 0.2s;
    }
    .source-link:hover {
        background: #2e3460;
        color: #aaccff !important;
    }
    .sources-section {
        margin-top: 20px;
        padding-top: 16px;
        border-top: 1px solid #2e3250;
    }
    .sources-title {
        color: #888;
        font-size: 13px;
        margin-bottom: 10px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .title-area { text-align: center; padding: 10px 0 30px 0; }
    h1 { color: #ffffff !important; }
    .stTextInput > div > div > input {
        background-color: #1e2130;
        color: white;
        border: 1px solid #2e3250;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ─── STATE ─────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    question:       str
    search_queries: list[str]
    search_results: list[str]
    sources:        list[dict]   # ← YENİ: url + title bilgisi
    critique:       str
    final_answer:   str

# ─── AJANLAR ───────────────────────────────────────────────────────────────────
def make_agents():
    llm    = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY, temperature=0.3)
    tavily = TavilyClient(api_key=TAVILY_API_KEY)

    def planner_agent(state):
        prompt = f"""Sen bir araştırma planlayıcısısın.
Kullanıcı sorusu: "{state['question']}"
Bu soruyu kapsamlı biçimde araştırmak için 3 farklı arama sorgusu üret.
Sadece sorguları yaz, her biri ayrı satırda, numara veya işaret olmadan."""
        response = llm.invoke(prompt)
        queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()][:3]
        return {**state, "search_queries": queries}

    def search_agent(state):
        results = []
        sources = []
        for query in state["search_queries"]:
            try:
                r = tavily.search(query=query, max_results=2)
                for item in r.get("results", []):
                    results.append(f"[{item['title']}]\n{item['content'][:400]}")
                    # URL ve başlık kaydediliyor
                    url = item.get("url", "")
                    title = item.get("title", url)
                    if url and not any(s["url"] == url for s in sources):
                        sources.append({"title": title, "url": url})
            except:
                pass
        return {**state, "search_results": results, "sources": sources}

    def critic_agent(state):
        results_text = "\n\n".join(state["search_results"])
        prompt = f"""Sen eleştirel bir değerlendiricisin.
Kullanıcı sorusu: "{state['question']}"
Bulunan bilgiler:
{results_text[:2000]}
Kısa değerlendirme yap (2-3 cümle): bilgiler yeterli mi, eksik var mı?"""
        response = llm.invoke(prompt)
        return {**state, "critique": response.content}

    def writer_agent(state):
        results_text = "\n\n".join(state["search_results"])
        prompt = f"""Sen bir uzman araştırma yazarısın.
Kullanıcı sorusu: "{state['question']}"
Araştırma bulguları:
{results_text[:3000]}
Eleştirmen notu: {state['critique']}
Bu soruyu kapsamlı, akıcı ve Türkçe olarak cevapla. Madde madde veya paragraf paragraf yaz. Sonunda kısa özet ekle."""
        response = llm.invoke(prompt)
        return {**state, "final_answer": response.content}

    return planner_agent, search_agent, critic_agent, writer_agent

# ─── UI ────────────────────────────────────────────────────────────────────────
st.markdown('<div class="title-area">', unsafe_allow_html=True)
st.title("🤖 Multi-Agent Research Assistant")
st.caption("Groq · LLaMA 3.3 70B · Tavily · LangGraph")
st.markdown('</div>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    question = st.text_input("", placeholder="Araştırmak istediğiniz soruyu yazın...", label_visibility="collapsed")
    run_btn  = st.button("🔍 Araştır", use_container_width=True, type="primary")

with col2:
    st.markdown("")

AGENTS = [
    ("🧠", "Planner",  "Arama sorguları üretiyor..."),
    ("🔍", "Search",   "Web araması yapıyor..."),
    ("🔎", "Critic",   "Bilgileri değerlendiriyor..."),
    ("✍️", "Writer",   "Cevap yazıyor..."),
]

def render_agents(done=0, active=-1):
    for i, (icon, name, desc) in enumerate(AGENTS):
        if i < done:
            cls, status = "done",    "✅"
        elif i == active:
            cls, status = "active",  "⏳"
        else:
            cls, status = "waiting", "○"
        st.markdown(
            f'<div class="agent-box {cls}">{icon} <b>{name} Agent</b> &nbsp; {status}<br>'
            f'<small>{desc if i == active else ("Tamamlandı" if i < done else "Bekliyor")}</small></div>',
            unsafe_allow_html=True
        )

agent_area  = st.empty()
result_area = st.empty()

with agent_area.container():
    render_agents()

if run_btn and question.strip():
    if not GROQ_API_KEY or not TAVILY_API_KEY:
        st.error("❌ .env dosyasında GROQ_API_KEY ve TAVILY_API_KEY eksik!")
        st.stop()

    # ← YENİ: Yeni soru gelince önceki sonuçları temizle
    result_area.empty()

    planner_agent, search_agent, critic_agent, writer_agent = make_agents()

    state: AgentState = {
        "question":       question,
        "search_queries": [],
        "search_results": [],
        "sources":        [],
        "critique":       "",
        "final_answer":   "",
    }

    steps = [
        (planner_agent, "Planner"),
        (search_agent,  "Search"),
        (critic_agent,  "Critic"),
        (writer_agent,  "Writer"),
    ]

    for i, (fn, name) in enumerate(steps):
        with agent_area.container():
            render_agents(done=i, active=i)
        state = fn(state)

    with agent_area.container():
        render_agents(done=4)

    # ─── SONUÇ + LİNKLER ───────────────────────────────────────────────────────
    with result_area.container():
        st.markdown("---")
        st.markdown("### 📋 Araştırma Sonucu")

        # Cevap metni + kaynaklar tek kutuda
        sources_html = ""
        if state["sources"]:
            links = "".join(
                f'<a class="source-link" href="{s["url"]}" target="_blank" rel="noopener">🔗 {s["title"][:60]}</a>'
                for s in state["sources"]
            )
            sources_html = f'''
            <div class="sources-section">
                <div class="sources-title">📚 Kaynaklar</div>
                {links}
            </div>'''

        st.markdown(
            f'<div class="result-box">'
            f'{state["final_answer"].replace(chr(10), "<br>")}'
            f'{sources_html}'
            f'</div>',
            unsafe_allow_html=True
        )

        with st.expander("🔎 Critic Agent Değerlendirmesi"):
            st.write(state["critique"])

        with st.expander("🧠 Üretilen Arama Sorguları"):
            for q in state["search_queries"]:
                st.markdown(f"- {q}")

elif run_btn:
    st.warning("Lütfen bir soru girin.")
