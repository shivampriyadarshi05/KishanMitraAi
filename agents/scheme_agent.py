"""
scheme_agent.py — Government Scheme Finder Agent

Identifies and explains relevant Indian government agricultural
schemes, subsidies, loans, and insurance programs.
"""

from utils.gemini_config import call_gemini_text


def scheme_agent_node(state: dict) -> dict:
    """
    LangGraph Node: Government Scheme Agent
    
    - Finds top 3 most relevant government schemes for the farmer
    - Only mentions real Indian government schemes
    - Provides application steps, benefits, and helpline numbers
    - Responds in the farmer's selected language with native script
    """
    query = state.get("query", "")
    language = state.get("language", "English")
    crop_name = state.get("crop_name", "unknown")
    state_name = state.get("state_name", "unknown")

    # ── Build the scheme finder prompt ──────────────────────
    prompt = f"""You are the Government Scheme Agent of KisanMitra AI — an expert on Indian agricultural policies, government schemes, subsidies, and farmer welfare programs.

⚠️ CRITICAL LANGUAGE RULE: You MUST respond ONLY in {language} using its native script. Do NOT use Roman/English transliteration. Write every word in the native {language} script.

Farmer's query: {query}
Farmer's state: {state_name}
Farmer's crop: {crop_name}

List the TOP 3 most relevant REAL Indian government schemes for this farmer. Only mention actual, existing schemes such as:
PM-KISAN, PMFBY (Pradhan Mantri Fasal Bima Yojana), KCC (Kisan Credit Card), eNAM, PM Krishi Sinchayee Yojana, Soil Health Card Scheme, Paramparagat Krishi Vikas Yojana, National Mission on Sustainable Agriculture, Rashtriya Krishi Vikas Yojana, Sub-Mission on Agricultural Mechanization, or relevant state-level schemes.

For EACH of the 3 schemes, use this exact format:

🏛️ योजना का नाम: [Full official name of the scheme]
✅ फायदा: [Main benefit explained in simple words a farmer can understand]
📋 आवेदन कैसे करें: [Step-by-step simple application process — where to go, what documents needed]
💰 राशि/लाभ: [Exact amount or benefit — e.g., ₹6000/year, 2% interest subsidy, etc.]
📞 हेल्पलाइन: [Official helpline number for this scheme]

➖➖➖➖➖➖➖➖➖➖

(Repeat the above format for all 3 schemes)

IMPORTANT: Translate ALL the text above (including the labels after emojis) into {language} using native script. The emojis and separator line should remain as-is. Use factually accurate information about real government schemes."""

    # ── Call Gemini ──────────────────────────────────────────
    result = call_gemini_text(prompt)

    # ── Update state ────────────────────────────────────────
    return {
        **state,
        "scheme_result": result,
        "agents_used": state.get("agents_used", []) + ["📋 Scheme Agent"],
    }
