"""
workflow.py — LangGraph State Graph for KisanMitra AI

Defines the FarmerState schema, builds the StateGraph with all
6 nodes, sets up conditional routing from the Master Agent to
specialist agents, and compiles the final runnable graph.

Flow:
  Farmer Input → Master Agent → Route by Intent
                 ├─ crop_disease → Crop Agent → Aggregator → END
                 ├─ weather      → Weather Agent → Aggregator → END
                 ├─ mandi_price  → Mandi Agent → Aggregator → END
                 ├─ scheme       → Scheme Agent → Aggregator → END
                 └─ general      → Aggregator → END
"""

from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, END

from agents.master_agent import master_agent_node
from agents.crop_agent import crop_agent_node
from agents.weather_agent import weather_agent_node
from agents.mandi_agent import mandi_agent_node
from agents.scheme_agent import scheme_agent_node


# ═══════════════════════════════════════════════════════════
# STATE SCHEMA
# ═══════════════════════════════════════════════════════════

class FarmerState(TypedDict):
    """Typed state dictionary that flows through the LangGraph."""
    query: str                      # Farmer's input question
    language: str                   # Selected language (e.g. "Hindi")
    image: Optional[object]         # PIL Image if uploaded, else None
    intent: str                     # Detected intent from Master Agent
    crop_name: Optional[str]        # Extracted crop name
    location: Optional[str]         # Extracted district/city
    state_name: Optional[str]       # Extracted Indian state
    crop_result: str                # Output from Crop Agent
    weather_result: str             # Output from Weather Agent
    mandi_result: str               # Output from Mandi Agent
    scheme_result: str              # Output from Scheme Agent
    agents_used: List[str]          # List of agent badges used
    final_response: str             # Aggregated final response


# ═══════════════════════════════════════════════════════════
# NODE 6: RESPONSE AGGREGATOR
# ═══════════════════════════════════════════════════════════

def response_aggregator_node(state: dict) -> dict:
    """
    Combines all specialist agent results into a single,
    well-formatted final response with agent workflow badges.
    """
    agents_used = state.get("agents_used", [])
    crop_result = state.get("crop_result", "")
    weather_result = state.get("weather_result", "")
    mandi_result = state.get("mandi_result", "")
    scheme_result = state.get("scheme_result", "")

    # ── Build agent badges string ───────────────────────────
    badges = " → ".join(agents_used) if agents_used else "No agents"

    # ── Assemble the final response ─────────────────────────
    sections = []
    sections.append(f"🤖 **KisanMitra AI Response**\n")
    sections.append(f"**Agents Used:** {badges}\n")
    sections.append("━━━━━━━━━━━━━━━━━━━━━━\n")

    # Add each non-empty specialist result
    if crop_result:
        sections.append(crop_result)
        sections.append("")

    if weather_result:
        sections.append(weather_result)
        sections.append("")

    if mandi_result:
        sections.append(mandi_result)
        sections.append("")

    if scheme_result:
        sections.append(scheme_result)
        sections.append("")

    # If no specialist was invoked, provide a general response note
    if not any([crop_result, weather_result, mandi_result, scheme_result]):
        language = state.get("language", "English")
        query = state.get("query", "")
        from utils.gemini_config import call_gemini_text

        general_prompt = f"""You are KisanMitra AI — a friendly, knowledgeable farming assistant for Indian farmers.

⚠️ CRITICAL LANGUAGE RULE: You MUST respond ONLY in {language} using its native script. Do NOT use Roman/English transliteration.

The farmer asked: "{query}"

This is a general farming question. Give a helpful, practical answer in simple words that a farmer can understand. Keep your response well-structured with emojis and bullet points."""

        general_result = call_gemini_text(general_prompt)
        sections.append(general_result)
        sections.append("")

    sections.append("━━━━━━━━━━━━━━━━━━━━━━")
    sections.append("🌾 **KisanMitra AI** | HackArena 2.0")

    final_response = "\n".join(sections)

    return {
        **state,
        "final_response": final_response,
        "agents_used": agents_used + ["📦 Aggregator"],
    }


# ═══════════════════════════════════════════════════════════
# ROUTING LOGIC
# ═══════════════════════════════════════════════════════════

def route_after_master(state: dict) -> str:
    """
    Conditional routing function called after the Master Agent.
    Routes to the appropriate specialist based on detected intent.
    """
    intent = state.get("intent", "general")

    if intent == "crop_disease":
        return "crop_agent"
    elif intent == "weather":
        return "weather_agent"
    elif intent == "mandi_price":
        return "mandi_agent"
    elif intent == "scheme":
        return "scheme_agent"
    else:
        return "aggregator"


# ═══════════════════════════════════════════════════════════
# BUILD THE LANGGRAPH
# ═══════════════════════════════════════════════════════════

# 1. Create the StateGraph with our state schema
workflow = StateGraph(FarmerState)

# 2. Add all 6 nodes
workflow.add_node("master", master_agent_node)
workflow.add_node("crop_agent", crop_agent_node)
workflow.add_node("weather_agent", weather_agent_node)
workflow.add_node("mandi_agent", mandi_agent_node)
workflow.add_node("scheme_agent", scheme_agent_node)
workflow.add_node("aggregator", response_aggregator_node)

# 3. Set entry point
workflow.set_entry_point("master")

# 4. Add conditional edges from Master Agent
workflow.add_conditional_edges(
    "master",
    route_after_master,
    {
        "crop_agent": "crop_agent",
        "weather_agent": "weather_agent",
        "mandi_agent": "mandi_agent",
        "scheme_agent": "scheme_agent",
        "aggregator": "aggregator",
    },
)

# 5. All specialist agents flow into the aggregator
workflow.add_edge("crop_agent", "aggregator")
workflow.add_edge("weather_agent", "aggregator")
workflow.add_edge("mandi_agent", "aggregator")
workflow.add_edge("scheme_agent", "aggregator")

# 6. Aggregator is the terminal node
workflow.add_edge("aggregator", END)

# 7. Compile the graph into a runnable
kisan_graph = workflow.compile()

print("[OK] KisanMitra AI LangGraph compiled successfully!")
