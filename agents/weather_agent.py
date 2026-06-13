"""
weather_agent.py — Weather Advisory Agent

Provides weather-based farming advice including sowing schedules,
irrigation tips, harvest timing, and weather warnings.
"""

from utils.gemini_config import call_gemini_text


def weather_agent_node(state: dict) -> dict:
    """
    LangGraph Node: Weather Advisory Agent
    
    - Generates practical weather-based farming guidance
    - Considers the farmer's location, crop, and query
    - Responds in the farmer's selected language with native script
    """
    query = state.get("query", "")
    language = state.get("language", "English")
    location = state.get("location", "unknown")
    crop_name = state.get("crop_name", "unknown")

    # ── Build the weather advisory prompt ───────────────────
    prompt = f"""You are the Weather Advisory Agent of KisanMitra AI — a meteorology expert specializing in Indian agriculture.

⚠️ CRITICAL LANGUAGE RULE: You MUST respond ONLY in {language} using its native script. Do NOT use Roman/English transliteration. Write every word in the native {language} script.

Farmer's location: {location}
Farmer's crop: {crop_name}
Farmer's query: {query}

Provide practical, actionable weather-based farming advice in this exact format:

🌤️ आपके क्षेत्र का मौसम: [Current weather outlook and forecast for the farmer's region. If location is unknown, give general advice for the current Indian agricultural season]

🌱 बुवाई की सलाह: [When to sow, soil temperature requirements, best time window for the crop]

💧 सिंचाई की सलाह: [Irrigation schedule recommendation based on weather — how often, how much water, best time of day]

🌾 कटाई का समय: [Harvest timing guidance based on crop maturity and weather conditions]

⚠️ मौसम चेतावनी: [Any weather warnings — heavy rain, heatwave, frost, pest-favorable conditions]

💡 इस हफ्ते की सलाह: [One specific, practical farming tip for this week based on the season and weather]

IMPORTANT: Translate ALL the text above (including the labels after emojis) into {language} using native script. The emojis should remain as-is. Use simple farming vocabulary that a rural farmer would understand."""

    # ── Call Gemini ──────────────────────────────────────────
    result = call_gemini_text(prompt)

    # ── Update state ────────────────────────────────────────
    return {
        **state,
        "weather_result": result,
        "agents_used": state.get("agents_used", []) + ["🌦️ Weather Agent"],
    }
