# 🌾 KisanMitra AI — Multi-Agent Farming Assistant

> **Your Intelligent Farming Companion** | Built for India's 146M+ Farmers  
> 🏆 **HackArena 2.0** | Powered by LangGraph + Google Gemini

---

## 🎯 What is KisanMitra AI?

KisanMitra AI is a **multi-agent AI system** that helps Indian farmers get expert agricultural advice through a simple chat interface. Farmers can ask questions in **13 Indian languages**, upload crop photos for disease diagnosis, get real-time mandi prices, find government schemes, and receive weather-based farming advice.

---

## 🏗️ Architecture — Multi-Agent Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    🌾 KisanMitra AI                         │
│              Multi-Agent Architecture                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  👨‍🌾 Farmer Input (Text / Photo / Voice)                    │
│         │                                                   │
│         ▼                                                   │
│  ┌──────────────────────┐                                   │
│  │  🧠 Master Agent     │  ← Detects intent via Gemini     │
│  │  (Intent Detection)  │  ← Extracts crop, location, state│
│  └──────────┬───────────┘                                   │
│             │                                               │
│     ┌───────┼───────┬───────────┬──────────┐               │
│     ▼       ▼       ▼           ▼          ▼               │
│  ┌──────┐┌──────┐┌──────┐  ┌──────┐  ┌─────────┐         │
│  │🌿Crop││🌦️Wthr││📈Mandi│  │📋Schme│  │ General │         │
│  │Agent ││Agent ││Agent │  │Agent │  │  Query  │         │
│  └──┬───┘└──┬───┘└──┬───┘  └──┬───┘  └────┬────┘         │
│     │       │       │         │            │               │
│     └───────┴───────┴─────────┴────────────┘               │
│                     │                                       │
│                     ▼                                       │
│          ┌─────────────────────┐                            │
│          │  📦 Aggregator      │  ← Combines all results   │
│          │  (Response Builder) │  ← Formats final answer   │
│          └─────────────────────┘                            │
│                     │                                       │
│                     ▼                                       │
│          🌾 Final Response to Farmer                        │
│          (in selected language)                             │
└─────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **Multi-Agent AI** | 6 specialized LangGraph agents working together |
| 🌿 **Crop Disease Diagnosis** | Photo + text analysis using Gemini Vision |
| 📈 **Mandi Price Intelligence** | Market prices, sell/wait advice, best mandis |
| 📋 **Government Schemes** | Real Indian schemes — PM-KISAN, PMFBY, KCC |
| 🌦️ **Weather Advisory** | Sowing, irrigation, harvest timing advice |
| 🗣️ **13 Indian Languages** | Native script responses (no transliteration) |
| 📷 **Photo Upload** | Analyze crop images with Gemini Vision |
| 🔄 **Visible Agent Flow** | See which agents handled your query |

---

## 🗣️ Supported Languages (13)

| # | Language | Script |
|---|----------|--------|
| 1 | 🇮🇳 English | Latin |
| 2 | हिंदी (Hindi) | देवनागरी |
| 3 | বাংলা (Bengali) | বাংলা |
| 4 | मराठी (Marathi) | देवनागरी |
| 5 | తెలుగు (Telugu) | తెలుగు |
| 6 | தமிழ் (Tamil) | தமிழ் |
| 7 | ગુજરાતી (Gujarati) | ગુજરાતી |
| 8 | ಕನ್ನಡ (Kannada) | ಕನ್ನಡ |
| 9 | മലയാളം (Malayalam) | മലയാളം |
| 10 | ਪੰਜਾਬੀ (Punjabi) | ਗੁਰਮੁਖੀ |
| 11 | ଓଡ଼ିଆ (Odia) | ଓଡ଼ିଆ |
| 12 | অসমীয়া (Assamese) | অসমীয়া |
| 13 | اردو (Urdu) | نستعلیق |

---

## 🛠️ Tech Stack

- **UI**: Gradio 4.0+ (gr.Blocks with custom theme)
- **Agent Framework**: LangGraph (StateGraph)
- **LLM + Vision**: Google Gemini 1.5 Flash
- **Python**: 3.10+
- **Deployment**: HuggingFace Spaces (free)

---

## 🚀 Quick Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/kisanmitra-ai.git
cd kisanmitra-ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
```bash
cp .env.example .env
```
Edit `.env` and add your Google Gemini API key:
```
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

> 💡 Get a free Gemini API key at: https://aistudio.google.com/app/apikey

### 4. Run the app
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:7860
```

---

## 📁 Project Structure

```
kisanmitra-ai/
├── app.py                 ← Main Gradio app + UI
├── agents/
│   ├── __init__.py
│   ├── master_agent.py    ← Intent detection (LangGraph node)
│   ├── crop_agent.py      ← Disease diagnosis (LangGraph node)
│   ├── weather_agent.py   ← Weather advisory (LangGraph node)
│   ├── mandi_agent.py     ← Price intelligence (LangGraph node)
│   └── scheme_agent.py    ← Govt schemes (LangGraph node)
├── graph/
│   ├── __init__.py
│   └── workflow.py        ← LangGraph StateGraph setup
├── utils/
│   ├── __init__.py
│   └── gemini_config.py   ← Gemini SDK config + helpers
├── .env                   ← API key (gitignored)
├── .env.example           ← Template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🌐 Deploy on HuggingFace Spaces

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces)
2. Select **Gradio** as the SDK
3. Upload all project files
4. Add `GEMINI_API_KEY` as a **Secret** in Space Settings
5. The app will auto-deploy and be accessible publicly

---

## 📞 Kisan Helpline

**Toll-Free**: 1800-180-1551  
Available 24/7 for Indian farmers

---

## 🏆 Team

**HackArena 2.0**

---

<p align="center">
  <b>🌾 KisanMitra AI — Empowering India's Farmers with AI 🌾</b>
</p>
