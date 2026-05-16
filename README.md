# 🤖 Multi-Agent Research Assistant

LangGraph + Groq (llama-3.3-70b) + Tavily kullanarak çalışan
4 ajanlı araştırma sistemi.

## Mimari

```
Kullanıcı sorusu
      ↓
 🧠 Planner Agent   → Soruyu analiz eder, 3 arama sorgusu üretir
      ↓
 🔍 Search Agent    → Tavily ile web araması yapar
      ↓
 🔎 Critic Agent    → Bilgilerin yeterliliğini değerlendirir
      ↓
 ✍️  Writer Agent   → Kapsamlı, akıcı Türkçe cevap yazar
      ↓
 Kullanıcıya cevap
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# API key'leri set et
export GROQ_API_KEY="gsk_..."
export TAVILY_API_KEY="tvly-..."

# Çalıştır
python agent.py
```

## Modeller

- **LLM:** `llama-3.3-70b-versatile` via Groq (ücretsiz, open source)
- **Arama:** Tavily API (ücretsiz tier: 1000 istek/ay)
- **Framework:** LangGraph (multi-agent orchestration)
