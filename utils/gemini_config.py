"""
gemini_config.py — Gemini LLM Configuration for KisanMitra AI

Handles API key loading, model initialization, and provides
helper functions for text and vision (multimodal) calls.
Uses the new google-genai SDK (replaces deprecated google.generativeai).
"""

import os
import sys
import json
from google import genai
from PIL import Image
from dotenv import load_dotenv

# ── Fix Windows console encoding for emojis ────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Load environment variables ──────────────────────────────
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY", "")

if not API_KEY:
    print("WARNING: GEMINI_API_KEY not found in .env file.")
    print("   Please create a .env file with: GEMINI_API_KEY=your_key_here")

# ── Initialize Gemini Client ───────────────────────────────
client = genai.Client(api_key=API_KEY) if API_KEY else None

# ── Model name ──────────────────────────────────────────────
MODEL_NAME = "gemini-2.0-flash"

# ── Language map — 13 Indian languages ──────────────────────
lang_map = {
    "🇮🇳 English":          "English",
    "हिंदी (Hindi)":        "Hindi",
    "বাংলা (Bengali)":      "Bengali",
    "मराठी (Marathi)":      "Marathi",
    "తెలుగు (Telugu)":      "Telugu",
    "தமிழ் (Tamil)":        "Tamil",
    "ગુજરાતી (Gujarati)":  "Gujarati",
    "ಕನ್ನಡ (Kannada)":     "Kannada",
    "മലയാളം (Malayalam)":  "Malayalam",
    "ਪੰਜਾਬੀ (Punjabi)":    "Punjabi",
    "ଓଡ଼ିଆ (Odia)":        "Odia",
    "অসমীয়া (Assamese)":  "Assamese",
    "اردو (Urdu)":          "Urdu",
}

# ── Language confirmation messages ──────────────────────────
lang_confirm = {
    "English":   "Responding in English 🇮🇳",
    "Hindi":     "हिंदी में जवाब देंगे ✅",
    "Bengali":   "বাংলায় উত্তর দেওয়া হবে ✅",
    "Marathi":   "मराठीत उत्तर देणार ✅",
    "Telugu":    "తెలుగులో సమాధానం ✅",
    "Tamil":     "தமிழில் பதில் ✅",
    "Gujarati":  "ગુજરાતીમાં જવાબ ✅",
    "Kannada":   "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರ ✅",
    "Malayalam":  "മലയാളത്തിൽ മറുപടി ✅",
    "Punjabi":   "ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ✅",
    "Odia":      "ଓଡ଼ିଆରେ ଉତ୍ତର ✅",
    "Assamese":  "অসমীয়াত উত্তৰ ✅",
    "Urdu":      "اردو میں جواب ✅",
}


def call_gemini_text(prompt: str) -> str:
    """
    Send a text prompt to Gemini and return the response.
    Uses the new google-genai Client SDK.
    """
    if not client:
        return "🔑 API key not configured. Please add GEMINI_API_KEY to .env file."

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        return response.text.strip()

    except Exception as e:
        return _handle_gemini_error(e)


def call_gemini_vision(prompt: str, image) -> str:
    """
    Send a text prompt + PIL image to Gemini (multimodal)
    and return the response. Used for crop disease image analysis.
    Uses the new google-genai Client SDK.
    """
    if not client:
        return "🔑 API key not configured. Please add GEMINI_API_KEY to .env file."

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[prompt, image],
        )
        return response.text.strip()

    except Exception as e:
        return _handle_gemini_error(e)


def _handle_gemini_error(e: Exception) -> str:
    """
    Maps common Gemini API errors to user-friendly messages.
    Never exposes raw tracebacks.
    """
    error_msg = str(e).lower()

    if "429" in error_msg or "quota" in error_msg or "resource_exhausted" in error_msg:
        return (
            "⏳ KisanMitra AI is resting for a moment.\n"
            "Please wait 1 minute and try again.\n"
            "(Free API limit reached)"
        )
    elif "api_key" in error_msg or "invalid" in error_msg or "401" in error_msg:
        return "🔑 API key not configured. Please add GEMINI_API_KEY to .env file."
    elif "network" in error_msg or "connection" in error_msg or "timeout" in error_msg:
        return "📶 Connection issue. Please check internet and try again."
    else:
        print(f"[KisanMitra Error] {e}")  # Log for debugging
        return "❌ Something went wrong. Please try again."


def parse_json_response(text: str) -> dict:
    """
    Safely parse a JSON response from Gemini.
    Handles markdown code fences and malformed JSON.
    """
    # Strip markdown code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: try to find JSON object in the text
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end])
            except json.JSONDecodeError:
                pass
        # Return defaults if parsing fails entirely
        return {
            "intent": "general",
            "crop_name": "unknown",
            "location": "unknown",
            "state_name": "unknown",
        }
