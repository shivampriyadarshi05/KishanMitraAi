"""
master_agent.py — Master Agent (Intent Detection & Routing)

This is the brain of KisanMitra AI. It reads the farmer's query,
detects intent using Gemini, and extracts crop name, location, 
and state so the graph can route to the correct specialist agent.
"""

from utils.gemini_config import call_gemini_text, parse_json_response


def master_agent_node(state: dict) -> dict:
    """
    LangGraph Node: Master Agent
    
    - Calls Gemini to detect intent from farmer's query
    - Extracts: intent, crop_name, location, state_name
    - Adds itself to agents_used list
    """
    query = state.get("query", "")

    # ── Guard: empty query ──────────────────────────────────
    if not query.strip():
        return {
            **state,
            "intent": "general",
            "crop_name": "unknown",
            "location": "unknown",
            "state_name": "unknown",
            "agents_used": state.get("agents_used", []) + ["🧠 Master Agent"],
        }

    # ── Build the intent-detection prompt ───────────────────
    prompt = f"""You are the Master Agent of KisanMitra AI — an intelligent farming assistant for Indian farmers.

Read this farmer query carefully: "{query}"

Your job is to:
1. Detect the primary intent — choose exactly ONE from this list:
   • "crop_disease"  — the farmer mentions a sick crop, yellow/brown/spotted leaves, insects, pest attack, fungus, wilting, disease symptoms
   • "weather"       — the farmer asks about rain, sowing time, irrigation schedule, harvest timing, monsoon, temperature
   • "mandi_price"   — the farmer asks about selling price, mandi rates, market bhav, when to sell crop, MSP
   • "scheme"        — the farmer asks about government scheme, subsidy, loan, insurance, PM-KISAN, KCC, PMFBY
   • "general"       — any other general farming question that doesn't fit above categories

2. Extract these details from the query:
   • crop_name  — the specific crop mentioned (e.g. wheat, rice, cotton, tomato). Use "unknown" if no crop is mentioned.
   • location   — the district or city mentioned (e.g. Ahmedabad, Ludhiana, Nashik). Use "unknown" if not mentioned.
   • state_name — the Indian state mentioned (e.g. Gujarat, Punjab, Maharashtra). Use "unknown" if not mentioned.

Return ONLY this JSON object, nothing else — no explanation, no markdown:
{{
    "intent": "detected_intent",
    "crop_name": "crop name or unknown",
    "location": "location or unknown",
    "state_name": "state or unknown"
}}"""

    # ── Call Gemini for intent detection ────────────────────
    raw_response = call_gemini_text(prompt)
    parsed = parse_json_response(raw_response)

    # ── Update state with detected values ───────────────────
    return {
        **state,
        "intent": parsed.get("intent", "general"),
        "crop_name": parsed.get("crop_name", "unknown"),
        "location": parsed.get("location", "unknown"),
        "state_name": parsed.get("state_name", "unknown"),
        "agents_used": state.get("agents_used", []) + ["🧠 Master Agent"],
    }
