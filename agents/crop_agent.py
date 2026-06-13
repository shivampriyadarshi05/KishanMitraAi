"""
crop_agent.py — Crop Disease Diagnosis Agent

Analyzes crop issues from text descriptions or uploaded photos.
Uses Gemini Vision (multimodal) when an image is provided,
otherwise falls back to text-based analysis.
"""

from utils.gemini_config import call_gemini_text, call_gemini_vision


def crop_agent_node(state: dict) -> dict:
    """
    LangGraph Node: Crop Disease Agent
    
    - If image is present: uses Gemini Vision for multimodal diagnosis
    - If no image: uses text description from the farmer's query
    - Responds in the farmer's selected language with native script
    """
    query = state.get("query", "")
    language = state.get("language", "English")
    image = state.get("image", None)
    crop_name = state.get("crop_name", "unknown")

    # ── Build the crop diagnosis prompt ─────────────────────
    prompt = f"""You are the Crop Disease Diagnosis Agent of KisanMitra AI — an expert agricultural scientist and plant pathologist.

⚠️ CRITICAL LANGUAGE RULE: You MUST respond ONLY in {language} using its native script. Do NOT use Roman/English transliteration. Write every word in the native {language} script.

Farmer's crop: {crop_name}
Farmer's description: {query}

Analyze the crop issue carefully and provide your diagnosis in this exact format:

🌿 रोग/बीमारी पहचानी गई: [Name of the disease or pest identified]

📋 यह क्या है: [2-line simple explanation of what this disease/pest is, in words a farmer can easily understand]

⚠️ कारण: [Main cause — fungal, bacterial, viral, insect, nutrient deficiency, weather, etc.]

💊 उपचार:
• Step 1: [First treatment step with specific product/method]
• Step 2: [Second treatment step]
• Step 3: [Third treatment step]

🛡️ बचाव:
• Tip 1: [Preventive measure for future]
• Tip 2: [Another preventive tip]
• Tip 3: [Third prevention tip]

🏪 दुकान से खरीदें: [Specific medicine/pesticide/fungicide name and dosage to buy from an agricultural shop]

IMPORTANT: Translate ALL the text above (including the labels after emojis) into {language} using native script. The emojis should remain as-is. Use simple farming vocabulary that a rural farmer would understand."""

    # ── Call Gemini (vision or text) ────────────────────────
    if image is not None:
        result = call_gemini_vision(prompt, image)
    else:
        result = call_gemini_text(prompt)

    # ── Update state ────────────────────────────────────────
    return {
        **state,
        "crop_result": result,
        "agents_used": state.get("agents_used", []) + ["🌿 Crop Agent"],
    }
