"""
app.py — KisanMitra AI: Multi-Agent Farming Assistant

Main Gradio application with a rich UI featuring:
  • Chat interface with multi-agent workflow
  • Crop Disease diagnosis tab (photo + text)
  • Mandi Price intelligence tab
  • Government Scheme finder tab
  • Weather Advisory tab
  • 13 Indian language support

Powered by LangGraph + Google Gemini 1.5 Flash
Built for HackArena 2.0
"""

import sys
import gradio as gr

# ── Fix Windows console encoding for emojis ────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from graph.workflow import kisan_graph, FarmerState
from utils.gemini_config import (
    lang_map,
    lang_confirm,
    call_gemini_text,
    call_gemini_vision,
)


# ═══════════════════════════════════════════════════════════
# AGENT BADGE STYLING — maps agent names to colors
# ═══════════════════════════════════════════════════════════

AGENT_COLORS = {
    "🧠 Master Agent": "#4361EE",
    "🌿 Crop Agent":   "#2D6A4F",
    "🌦️ Weather Agent": "#1565C0",
    "📈 Mandi Agent":  "#E65100",
    "📋 Scheme Agent": "#6A0572",
    "📦 Aggregator":   "#37474F",
}


def _build_agent_badges_html(agents_used: list) -> str:
    """Generate styled HTML badges showing which agents were activated."""
    if not agents_used:
        return "<p style='color:#6B8F71'>No agents activated yet.</p>"

    badges = []
    for agent in agents_used:
        color = AGENT_COLORS.get(agent, "#555555")
        badges.append(
            f'<span style="background:{color}; color:white; '
            f'padding:6px 14px; border-radius:20px; font-size:13px; '
            f'font-weight:500; display:inline-block; margin:3px;">'
            f'{agent}</span>'
        )

    # Build the flow arrow visualization
    flow_arrows = " → ".join(agents_used)

    html = f"""
    <div style="background: linear-gradient(135deg, #f0f9f0, #e8f5e9); 
                padding: 18px; border-radius: 12px; 
                border: 1px solid #c8e6c9; margin-bottom: 8px;">
        <p style="font-weight:600; color:#1B5E20; margin:0 0 10px 0; font-size:14px;">
            🔄 Agent Workflow Pipeline:
        </p>
        <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px;">
            {''.join(badges)}
        </div>
        <p style="color:#2E7D32; font-size:12px; margin:8px 0 0 0; 
                  font-family:monospace; background:#fff; padding:8px; 
                  border-radius:6px; border:1px dashed #a5d6a7;">
            📊 Flow: {flow_arrows}
        </p>
    </div>
    """
    return html


# ═══════════════════════════════════════════════════════════
# BACKEND FUNCTION 1: run_agent
# ═══════════════════════════════════════════════════════════

def run_agent(query: str, language: str, image=None) -> tuple:
    """
    Build the initial FarmerState, invoke the LangGraph,
    and return (final_response, agents_used_list).
    """
    # ── Resolve language from dropdown label ────────────────
    resolved_lang = lang_map.get(language, "English")

    # ── Build initial state ─────────────────────────────────
    initial_state: FarmerState = {
        "query": query,
        "language": resolved_lang,
        "image": image,
        "intent": "",
        "crop_name": "",
        "location": "",
        "state_name": "",
        "crop_result": "",
        "weather_result": "",
        "mandi_result": "",
        "scheme_result": "",
        "agents_used": [],
        "final_response": "",
    }

    # ── Run the LangGraph ───────────────────────────────────
    result = kisan_graph.invoke(initial_state)

    return result.get("final_response", ""), result.get("agents_used", [])


# ═══════════════════════════════════════════════════════════
# BACKEND FUNCTION 2: chat_response
# ═══════════════════════════════════════════════════════════

def chat_response(message: str, history: list, language: str, image=None):
    """
    Process a chat message through the multi-agent pipeline.
    Returns updated chat history and agent badges HTML.
    """
    # ── Guard: empty input ──────────────────────────────────
    if not message or not message.strip():
        return history, "<p style='color:#E65100'>🙏 Please type your question or upload a photo.</p>"

    try:
        # Run the multi-agent graph
        final_response, agents_used = run_agent(message, language, image)

        # Append to chat history
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": final_response})

        # Build agent badges HTML
        badges_html = _build_agent_badges_html(agents_used)

        return history, badges_html

    except Exception as e:
        error_msg = str(e).lower()
        if "429" in error_msg or "quota" in error_msg:
            err = "⏳ KisanMitra AI is resting for a moment. Please wait 1 minute and try again. (Free API limit reached)"
        elif "api_key" in error_msg:
            err = "🔑 API key not configured. Please add GEMINI_API_KEY to .env file."
        else:
            print(f"[Chat Error] {e}")
            err = "❌ Something went wrong. Please try again."

        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": err})
        return history, "<p style='color:#c62828'>⚠️ Error occurred. See chat for details.</p>"


# ═══════════════════════════════════════════════════════════
# BACKEND FUNCTION 3: diagnose_crop
# ═══════════════════════════════════════════════════════════

def diagnose_crop(image, description: str, language: str):
    """
    Direct crop disease diagnosis — called from the Crop Disease tab.
    Forces intent to crop_disease and calls the agent pipeline.
    """
    if not image and (not description or not description.strip()):
        return "🙏 Please upload a crop photo or describe the problem."

    query = description or "Please diagnose this crop from the uploaded photo."

    try:
        final_response, _ = run_agent(query, language, image)
        return final_response
    except Exception as e:
        print(f"[Crop Diagnosis Error] {e}")
        return "❌ Something went wrong. Please try again."


# ═══════════════════════════════════════════════════════════
# BACKEND FUNCTION 4: get_mandi_price
# ═══════════════════════════════════════════════════════════

def get_mandi_price(crop: str, state: str, language: str):
    """
    Direct mandi price query — called from the Mandi Price tab.
    Builds a natural language query and runs the agent pipeline.
    """
    if not crop or not crop.strip():
        return "🙏 Please enter a crop name."

    query = f"What is the current mandi price of {crop} in {state or 'India'}? When should I sell?"

    try:
        final_response, _ = run_agent(query, language)
        return final_response
    except Exception as e:
        print(f"[Mandi Price Error] {e}")
        return "❌ Something went wrong. Please try again."


# ═══════════════════════════════════════════════════════════
# BACKEND FUNCTION 5: find_schemes
# ═══════════════════════════════════════════════════════════

def find_schemes(land: str, crop: str, bank: str, state: str, language: str):
    """
    Direct government scheme finder — called from the Govt Schemes tab.
    Builds a detailed query from form inputs and runs the pipeline.
    """
    if not crop or not crop.strip():
        return "🙏 Please enter your crop name."

    query = (
        f"I am a farmer in {state or 'India'} with {land or 'some'} land. "
        f"I grow {crop}. I {'have' if bank == 'Yes' else 'do not have'} a bank account. "
        f"What government schemes am I eligible for?"
    )

    try:
        final_response, _ = run_agent(query, language)
        return final_response
    except Exception as e:
        print(f"[Scheme Finder Error] {e}")
        return "❌ Something went wrong. Please try again."


# ═══════════════════════════════════════════════════════════
# BACKEND FUNCTION 6: get_weather
# ═══════════════════════════════════════════════════════════

def get_weather(location: str, crop: str, stage: str, language: str):
    """
    Direct weather advisory — called from the Weather Advisory tab.
    Builds a contextual query from form inputs.
    """
    if not location or not location.strip():
        return "🙏 Please enter your district or city."

    query = (
        f"I am in {location}. My crop is {crop or 'not specified'}. "
        f"Current stage: {stage or 'not specified'}. "
        f"Give me weather-based farming advice for this week."
    )

    try:
        final_response, _ = run_agent(query, language)
        return final_response
    except Exception as e:
        print(f"[Weather Advisory Error] {e}")
        return "❌ Something went wrong. Please try again."


# ═══════════════════════════════════════════════════════════
# BACKEND FUNCTION 7: update_language_status
# ═══════════════════════════════════════════════════════════

def update_language_status(language: str) -> str:
    """Returns a native-script confirmation string for the selected language."""
    resolved = lang_map.get(language, "English")
    return lang_confirm.get(resolved, "Responding in English 🇮🇳")


# ═══════════════════════════════════════════════════════════
# GRADIO UI — FULL LAYOUT
# ═══════════════════════════════════════════════════════════

# ── Custom theme ────────────────────────────────────────────
theme = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="emerald",
    font=gr.themes.GoogleFont("Poppins"),
)

# ── Custom CSS for extra polish ─────────────────────────────
custom_css = """
/* Overall page styling */
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

/* Header gradient animation */
@keyframes headerShimmer {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.header-banner {
    background: linear-gradient(135deg, #1E5128, #4E9F3D, #1E5128);
    background-size: 200% 200%;
    animation: headerShimmer 6s ease infinite;
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(30, 81, 40, 0.3);
}
.header-banner h1 {
    color: white;
    font-size: 2.5em;
    margin: 0;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
}
.header-banner p {
    color: #D8E9A8;
    font-size: 1.1em;
    margin: 8px 0 0 0;
}

/* Tab styling */
.tab-nav button {
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 12px 20px !important;
}
.tab-nav button.selected {
    border-bottom: 3px solid #2D6A4F !important;
    color: #1E5128 !important;
}

/* Send button pulse effect */
.send-btn:hover {
    transform: scale(1.02);
    box-shadow: 0 4px 15px rgba(78, 159, 61, 0.4);
    transition: all 0.3s ease;
}

/* Tips panel */
.tips-panel {
    background: linear-gradient(145deg, #F4FAF4, #E8F5E9);
    padding: 18px;
    border-radius: 12px;
    border-left: 4px solid #4E9F3D;
    margin-top: 10px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

/* Footer */
.footer-banner {
    background: linear-gradient(135deg, #1E5128, #4E9F3D);
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    margin-top: 20px;
    box-shadow: 0 2px 10px rgba(30, 81, 40, 0.2);
}
.footer-banner p {
    color: #D8E9A8;
    margin: 0;
    font-size: 14px;
}

/* Agent badge row */
.agent-badges {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin: 12px 0;
    padding: 10px;
    background: rgba(255,255,255,0.7);
    border-radius: 10px;
}
.agent-badge {
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 500;
    color: white;
    display: inline-block;
    box-shadow: 0 2px 6px rgba(0,0,0,0.15);
    transition: transform 0.2s ease;
}
.agent-badge:hover {
    transform: translateY(-2px);
}

/* Chatbot styling */
.chatbot-container .message {
    border-radius: 12px !important;
}
"""

# ── Build the Gradio app ───────────────────────────────────
with gr.Blocks(title="KisanMitra AI - Multi-Agent Farming Assistant") as demo:

    # ── HEADER ──────────────────────────────────────────────
    gr.HTML("""
    <div class="header-banner">
        <h1>🌾 KisanMitra AI</h1>
        <p>Your Intelligent Farming Companion | Powered by Multi-Agent AI</p>
        <p style="color:#A8D5A2; font-size:0.85em; margin-top:6px;">
            🧠 LangGraph · 🤖 Google Gemini · 🗣️ 13 Indian Languages · 🌾 Built for India's 146M+ Farmers
        </p>
    </div>
    """)

    # ── LANGUAGE SELECTOR ROW ───────────────────────────────
    with gr.Row():
        language_dropdown = gr.Dropdown(
            choices=list(lang_map.keys()),
            value="🇮🇳 English",
            label="🗣️ Select Your Language / अपनी भाषा चुनें",
            scale=2,
        )
        lang_status = gr.Textbox(
            label="Status",
            value="Responding in English 🇮🇳",
            interactive=False,
            scale=1,
        )

    # ── AGENT STATUS BADGES ─────────────────────────────────
    gr.HTML("""
    <div class="agent-badges">
        <span class="agent-badge" style="background:#4361EE;">🧠 Master Agent</span>
        <span class="agent-badge" style="background:#2D6A4F;">🌿 Crop Agent</span>
        <span class="agent-badge" style="background:#1565C0;">🌦️ Weather Agent</span>
        <span class="agent-badge" style="background:#E65100;">📈 Mandi Agent</span>
        <span class="agent-badge" style="background:#6A0572;">📋 Scheme Agent</span>
        <span class="agent-badge" style="background:#37474F;">📦 Aggregator</span>
    </div>
    """)

    # ── MAIN TABS ───────────────────────────────────────────
    with gr.Tabs():

        # ════════════════════════════════════════════════════
        # TAB 1: MAIN CHAT INTERFACE
        # ════════════════════════════════════════════════════
        with gr.TabItem("🤖 Chat with KisanMitra"):
            with gr.Row():
                # ── Left column: Chat ───────────────────────
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(
                        label="KisanMitra AI",
                        height=450,
                        show_label=True,
                    )
                    with gr.Row():
                        chat_input = gr.Textbox(
                            placeholder=(
                                "Ask anything… e.g. 'My tomato leaves are yellow' "
                                "or 'wheat price in Gujarat'"
                            ),
                            label="Your Question",
                            scale=4,
                            lines=2,
                        )
                        send_btn = gr.Button(
                            "🚀 Send",
                            variant="primary",
                            scale=1,
                            elem_classes=["send-btn"],
                        )
                    crop_image = gr.Image(
                        label="📷 Upload Crop Photo (optional)",
                        type="pil",
                        height=200,
                    )

                # ── Right column: Agent status + Tips ───────
                with gr.Column(scale=1):
                    agents_used_display = gr.HTML(
                        "<p style='color:#6B8F71; padding:15px;'>"
                        "Agent workflow will appear here after your first query…</p>"
                    )
                    gr.HTML("""
                    <div class="tips-panel">
                        <b style="color:#1E5128; font-size:15px;">💡 Try asking:</b>
                        <br><br>
                        🌿 <i>"My cotton crop has white spots on leaves"</i>
                        <br><br>
                        📈 <i>"When should I sell wheat in Punjab?"</i>
                        <br><br>
                        📋 <i>"What schemes am I eligible for in Gujarat?"</i>
                        <br><br>
                        🌦️ <i>"Should I irrigate my rice crop this week?"</i>
                        <br><br>
                        🌾 <i>"मेरी गेहूं की फसल में पीलापन है"</i>
                    </div>
                    """)

        # ════════════════════════════════════════════════════
        # TAB 2: CROP DISEASE DIAGNOSIS
        # ════════════════════════════════════════════════════
        with gr.TabItem("🌿 Crop Disease"):
            gr.HTML("""
            <div style="background: linear-gradient(135deg, #E8F5E9, #C8E6C9); 
                        padding:16px; border-radius:12px; margin-bottom:15px;">
                <h3 style="color:#1B5E20; margin:0;">🔬 Crop Disease Diagnosis</h3>
                <p style="color:#2E7D32; margin:5px 0 0 0;">
                    Upload a photo of your crop or describe the symptoms — our AI will diagnose the issue and suggest treatment.
                </p>
            </div>
            """)
            with gr.Row():
                crop_photo_input = gr.Image(
                    label="📷 Upload Crop Photo",
                    type="pil",
                    height=300,
                )
                with gr.Column():
                    crop_desc = gr.Textbox(
                        label="✍️ Describe the Problem",
                        placeholder="e.g. Yellow spots on leaves, stem turning black, tiny white insects…",
                        lines=4,
                    )
                    diagnose_btn = gr.Button(
                        "🔍 Diagnose My Crop",
                        variant="primary",
                        size="lg",
                    )
            crop_result_out = gr.Markdown(label="Diagnosis Result")

        # ════════════════════════════════════════════════════
        # TAB 3: MANDI PRICE
        # ════════════════════════════════════════════════════
        with gr.TabItem("📈 Mandi Price"):
            gr.HTML("""
            <div style="background: linear-gradient(135deg, #FFF3E0, #FFE0B2); 
                        padding:16px; border-radius:12px; margin-bottom:15px;">
                <h3 style="color:#E65100; margin:0;">📊 Mandi Price Intelligence</h3>
                <p style="color:#EF6C00; margin:5px 0 0 0;">
                    Get current market prices, best mandis to sell at, and smart sell/wait recommendations.
                </p>
            </div>
            """)
            with gr.Row():
                mandi_crop = gr.Textbox(
                    label="🌾 Crop Name",
                    placeholder="e.g. Wheat, Cotton, Tomato, Onion",
                )
                mandi_state = gr.Dropdown(
                    choices=[
                        "Gujarat", "Maharashtra", "Punjab", "Haryana",
                        "Uttar Pradesh", "Madhya Pradesh", "Rajasthan",
                        "Karnataka", "West Bengal", "Tamil Nadu",
                        "Andhra Pradesh", "Telangana", "Kerala",
                        "Odisha", "Assam", "Bihar", "Jharkhand",
                        "Chhattisgarh", "Other",
                    ],
                    label="📍 Your State",
                )
            mandi_btn = gr.Button(
                "📊 Get Price Advice",
                variant="primary",
            )
            mandi_result_out = gr.Markdown(label="Price Intelligence")

        # ════════════════════════════════════════════════════
        # TAB 4: GOVERNMENT SCHEMES
        # ════════════════════════════════════════════════════
        with gr.TabItem("📋 Govt Schemes"):
            gr.HTML("""
            <div style="background: linear-gradient(135deg, #F3E5F5, #E1BEE7); 
                        padding:16px; border-radius:12px; margin-bottom:15px;">
                <h3 style="color:#6A0572; margin:0;">🏛️ Government Scheme Finder</h3>
                <p style="color:#7B1FA2; margin:5px 0 0 0;">
                    Find real Indian government schemes you are eligible for — PM-KISAN, PMFBY, KCC, and more.
                </p>
            </div>
            """)
            with gr.Row():
                scheme_land = gr.Dropdown(
                    choices=[
                        "Less than 1 acre",
                        "1-5 acres",
                        "5-10 acres",
                        "More than 10 acres",
                    ],
                    label="📐 Land Size",
                )
                scheme_crop = gr.Textbox(
                    label="🌾 Your Crop",
                    placeholder="e.g. Wheat, Rice, Cotton",
                )
            with gr.Row():
                scheme_bank = gr.Radio(
                    choices=["Yes", "No"],
                    label="🏦 Do you have a bank account?",
                    value="Yes",
                )
                scheme_state = gr.Dropdown(
                    choices=[
                        "Gujarat", "Maharashtra", "Punjab", "Haryana",
                        "Uttar Pradesh", "Rajasthan", "Madhya Pradesh",
                        "Karnataka", "West Bengal", "Tamil Nadu",
                        "Andhra Pradesh", "Telangana", "Kerala",
                        "Odisha", "Assam", "Bihar", "Other",
                    ],
                    label="📍 Your State",
                )
            scheme_btn = gr.Button(
                "🏛️ Find My Schemes",
                variant="primary",
            )
            scheme_result_out = gr.Markdown(label="Eligible Schemes")

        # ════════════════════════════════════════════════════
        # TAB 5: WEATHER ADVISORY
        # ════════════════════════════════════════════════════
        with gr.TabItem("🌦️ Weather Advisory"):
            gr.HTML("""
            <div style="background: linear-gradient(135deg, #E3F2FD, #BBDEFB); 
                        padding:16px; border-radius:12px; margin-bottom:15px;">
                <h3 style="color:#1565C0; margin:0;">🌤️ Weather-Based Farming Advisory</h3>
                <p style="color:#1976D2; margin:5px 0 0 0;">
                    Get personalized weather advice for sowing, irrigation, harvesting, and crop protection.
                </p>
            </div>
            """)
            with gr.Row():
                weather_location = gr.Textbox(
                    label="📍 Your District / City",
                    placeholder="e.g. Ahmedabad, Ludhiana, Nashik",
                )
                weather_crop = gr.Textbox(
                    label="🌾 Your Crop",
                    placeholder="e.g. Cotton, Wheat, Rice",
                )
            weather_stage = gr.Dropdown(
                choices=[
                    "Planning to sow",
                    "Crop is growing",
                    "Ready to harvest",
                    "Post harvest",
                ],
                label="🌱 Current Farming Stage",
            )
            weather_btn = gr.Button(
                "🌦️ Get Weather Advice",
                variant="primary",
            )
            weather_result_out = gr.Markdown(label="Weather Advisory")

    # ── FOOTER ──────────────────────────────────────────────
    gr.HTML("""
    <div class="footer-banner">
        <p>
            🌾 <b>KisanMitra AI</b> — HackArena 2.0 | 
            Built for India's 146M+ Farmers | 
            📞 Kisan Helpline: <b>1800-180-1551</b>
        </p>
    </div>
    """)

    # ═══════════════════════════════════════════════════════
    # GRADIO EVENT CONNECTIONS
    # ═══════════════════════════════════════════════════════

    # ── Chat tab: Send button ───────────────────────────────
    send_btn.click(
        fn=chat_response,
        inputs=[chat_input, chatbot, language_dropdown, crop_image],
        outputs=[chatbot, agents_used_display],
    )

    # ── Chat tab: Enter key submit ──────────────────────────
    chat_input.submit(
        fn=chat_response,
        inputs=[chat_input, chatbot, language_dropdown, crop_image],
        outputs=[chatbot, agents_used_display],
    )

    # ── Crop Disease tab ────────────────────────────────────
    diagnose_btn.click(
        fn=diagnose_crop,
        inputs=[crop_photo_input, crop_desc, language_dropdown],
        outputs=[crop_result_out],
    )

    # ── Mandi Price tab ─────────────────────────────────────
    mandi_btn.click(
        fn=get_mandi_price,
        inputs=[mandi_crop, mandi_state, language_dropdown],
        outputs=[mandi_result_out],
    )

    # ── Govt Schemes tab ────────────────────────────────────
    scheme_btn.click(
        fn=find_schemes,
        inputs=[scheme_land, scheme_crop, scheme_bank, scheme_state, language_dropdown],
        outputs=[scheme_result_out],
    )

    # ── Weather Advisory tab ────────────────────────────────
    weather_btn.click(
        fn=get_weather,
        inputs=[weather_location, weather_crop, weather_stage, language_dropdown],
        outputs=[weather_result_out],
    )

    # ── Language selector change ────────────────────────────
    language_dropdown.change(
        fn=update_language_status,
        inputs=[language_dropdown],
        outputs=[lang_status],
    )


# ═══════════════════════════════════════════════════════════
# LAUNCH
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Starting KisanMitra AI - Multi-Agent Farming Assistant")
    print("Open: http://localhost:7860")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=theme,
        css=custom_css,
    )
