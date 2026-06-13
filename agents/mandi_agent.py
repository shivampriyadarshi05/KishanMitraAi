"""
mandi_agent.py — Mandi Price Intelligence Agent

Provides market price information, selling advice, best mandis
to sell at, and optimal timing for crop sales.
"""

from utils.gemini_config import call_gemini_text


def mandi_agent_node(state: dict) -> dict:
    """
    LangGraph Node: Mandi Price Agent
    
    - Gives market price intelligence for the farmer's crop
    - Recommends best mandis, sell/wait decision, and price range
    - Responds in the farmer's selected language with native script
    """
    query = state.get("query", "")
    language = state.get("language", "English")
    crop_name = state.get("crop_name", "unknown")
    state_name = state.get("state_name", "unknown")

    # ── Build the mandi price prompt ────────────────────────
    prompt = f"""You are the Mandi Price Intelligence Agent of KisanMitra AI — an expert in Indian agricultural commodity markets, APMC mandis, and crop pricing.

⚠️ CRITICAL LANGUAGE RULE: You MUST respond ONLY in {language} using its native script. Do NOT use Roman/English transliteration. Write every word in the native {language} script.

Crop: {crop_name}
State: {state_name}
Farmer's query: {query}

Provide practical market price and selling advice in this exact format:

📈 बाजार की स्थिति: [Current market conditions for this crop — is demand high/low, price trend up/down/stable, supply situation]

💡 बेचें या रुकें?: [Clear recommendation — should the farmer sell NOW or WAIT? Give specific reasoning based on market trends]

🏪 सबसे अच्छी मंडियां:
1. [Mandi name in the farmer's state] — [Why this mandi is good for this crop]
2. [Second best mandi] — [Reason]
3. [Third mandi option] — [Reason]

⏰ बेचने का सही समय: [Best timing to sell — which month, which day of week, morning vs evening arrival]

💰 अपेक्षित मूल्य: [Expected price range in ₹/quintal — give minimum, modal, and maximum price]

IMPORTANT: Translate ALL the text above (including the labels after emojis) into {language} using native script. The emojis should remain as-is. Use real Indian mandi names from the farmer's state. Prices should be realistic for the current season."""

    # ── Call Gemini ──────────────────────────────────────────
    result = call_gemini_text(prompt)

    # ── Update state ────────────────────────────────────────
    return {
        **state,
        "mandi_result": result,
        "agents_used": state.get("agents_used", []) + ["📈 Mandi Agent"],
    }
