# chat_agent.py
from __future__ import annotations
from typing import Optional, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv
import os
import re
import json

load_dotenv()

# Simple, robust JSON extractor prompt
PARSE_SYSTEM = """You are an extraction assistant. 
Extract structured trip parameters from the user's message.
Return ONLY a compact JSON object with keys:
- destination (string)
- days (int)
- budget_per_night (int, INR if given, else null)
- interests (string, comma-separated; may be empty)
Try to ask customer questions and try to fill this values.
If the value is unknown, use null. Do not include extra keys or commentary."""

def parse_user_message(msg: str) -> Dict[str, Any]:
    """
    Try LLM-based parsing. If API not available or fails, use regex fallback.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role":"system","content": PARSE_SYSTEM},
                    {"role":"user","content": msg}
                ],
                temperature=0.0,
                max_tokens=200
            )
            txt = resp.choices[0].message.content.strip()
            # Try to parse JSON safely
            data = json.loads(txt)
            return {
                "destination": data.get("destination"),
                "days": data.get("days"),
                "budget_per_night": data.get("budget_per_night"),
                "interests": data.get("interests"),
            }
        except Exception:
            pass  # fall back to regex

    # --- Regex fallback (very rough, but helpful) ---
    # destination: first capitalized word token (naive) or after 'to '
    dest = None
    m = re.search(r"\bto\s+([A-Za-z ]+)", msg, flags=re.I)
    if m:
        dest = m.group(1).strip().split(",")[0]
    if not dest:
        # pick a known city word if present
        for city in ["Delhi","Goa","Mumbai","Jaipur","Manali","Bengaluru","Chennai","Kolkata","Hyderabad","Pune","Udaipur","Agra"]:
            if re.search(fr"\b{city}\b", msg, flags=re.I):
                dest = city
                break

    # days
    days = None
    m = re.search(r"(\d+)\s*(day|days|d)\b", msg, flags=re.I)
    if m:
        days = int(m.group(1))

    # budget per night (supports ₹, rs, or numbers like 5000)
    budget = None
    m = re.search(r"(₹|rs\.?\s*)?(\d{3,6})\s*(per\s*night|/night)?", msg, flags=re.I)
    if m:
        budget = int(m.group(2))

    # interests: naive pick after 'prefer'/'interests' or list after 'like'
    interests = None
    m = re.search(r"(prefer|interests?|like)\s*[:\-]?\s*(.+)", msg, flags=re.I)
    if m:
        interests = m.group(2).strip()

    return {
        "destination": dest,
        "days": days,
        "budget_per_night": budget,
        "interests": interests,
    }
