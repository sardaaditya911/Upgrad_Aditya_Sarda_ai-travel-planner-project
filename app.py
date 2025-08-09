# app.py

import streamlit as st
import pandas as pd
from pathlib import Path

# Helpers you already created
from recommender import build_index, search
from itinerary_llm import generate_itinerary
from chat_agent import parse_user_message

# -------------------------------------------------
# Page setup
# -------------------------------------------------
st.set_page_config(page_title="AI Travel Planner", page_icon="🧳", layout="wide")
st.title("🧳 AI Travel Planner — India")

# -------------------------------------------------
# Data load + schema standardization
# -------------------------------------------------
project_root = Path(__file__).resolve().parent
data_path = project_root / "data" / "processed" / "clean_hotels.csv"

@st.cache_data(show_spinner=False)
def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, engine="python")

def coerce_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")

def map_first(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    # exact
    for k in candidates:
        if k in lower_map:
            return lower_map[k]
    # contains
    for want in candidates:
        for lc, orig in lower_map.items():
            if want in lc:
                return orig
    return None

def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame with columns: name, description, amenities, location, price, rating
    by mapping common variants from arbitrary hotel CSVs.
    """
    out = pd.DataFrame(index=df.index).copy()

    # name
    name_col = map_first(df, ["name","hotel_name","property_name","title"])
    if name_col is None:
        name_col = map_first(df, ["hotel"])
    if name_col is None:
        out["name"] = [f"Hotel {i+1}" for i in range(len(df))]
    else:
        out["name"] = df[name_col].astype(str).str.strip()

    # description (optional)
    desc_col = map_first(df, ["description","desc","about","overview","highlights","summary","details"])
    out["description"] = df[desc_col].astype(str).str.strip() if desc_col else ""

    # amenities (optional)
    amen_col = map_first(df, ["amenities","amenity_list","features","facilities","tags"])
    if amen_col:
        out["amenities"] = (
            df[amen_col].astype(str)
            .str.replace(r"[|,;/]+", "; ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
    else:
        out["amenities"] = ""

    # location from city/state or existing location-like columns
    city_col  = map_first(df, ["city","locality","area","district","place","town"])
    state_col = map_first(df, ["state","region","province"])
    loc_col   = map_first(df, ["location","address","city_state"])

    if city_col and state_col:
        loc_series = (
            df[city_col].astype(str).str.strip() + ", " +
            df[state_col].astype(str).str.strip()
        ).str.replace(r"^,\s*|\s*,\s*$", "", regex=True)
    elif city_col:
        loc_series = df[city_col].astype(str).str.strip()
    elif loc_col:
        loc_series = df[loc_col].astype(str).str.strip()
    else:
        loc_series = pd.Series([""] * len(df), index=df.index)
    out["location"] = loc_series.replace("nan", "", regex=False)

    # price (numeric)
    price_col = map_first(df, ["price","price_per_night","avg_price","cost","starting_price","room_price","tariff"])
    out["price"] = coerce_numeric(df[price_col]) if price_col else pd.NA

    # rating (numeric)
    rating_col = map_first(df, ["rating","ratings","review_score","stars","star_rating","avg_rating","score"])
    out["rating"] = coerce_numeric(df[rating_col]) if rating_col else pd.NA

    # tidy
    out["name"] = out["name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    out["location"] = out["location"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    # drop rows with completely empty names
    out = out[out["name"].str.len() > 0]

    # keep only target columns
    out = out[["name","description","amenities","location","price","rating"]]

    return out.reset_index(drop=True)

# Guard if file missing
if not data_path.exists():
    st.error(f"Missing data file: {data_path}\nRun your cleaner to create it.")
    st.stop()

raw_df = load_raw(data_path)
df = ensure_schema(raw_df)

with st.expander("🔍 Preview Hotel Dataset (standardized)"):
    st.dataframe(df.head(10))
    st.caption(f"Rows: {len(df)} | Columns: {list(df.columns)}")

# -------------------------------------------------
# Conversational chatbot (continuous; asks for Destination + Days + Budget before planning)
# -------------------------------------------------
st.divider()
st.header("💬 Travel Assistant (Conversational)")

# Initialize chat history and trip memory
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": (
                "Hi! Tell me your **destination**, **days**, **budget per night (₹)**, and **interests**.\n\n"
                "Example: **Pune for 3 days, budget 5000/night, cafes and forts.**\n"
                "Tip: You can type **exit** anytime to start a new trip."
            ),
        }
    ]

if "trip" not in st.session_state:
    st.session_state["trip"] = {
        "destination": None,
        "days": None,
        "budget_per_night": None,
        "interests": None,
        "hotels_context": [],
    }

# Show history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Always accept input (continuous chat)
user_input = st.chat_input("Type your message (or 'exit' to start a new trip)...")

def ask_for_missing(destination, days, budget):
    needed = []
    if not destination:
        needed.append("destination (e.g., **Goa**, **Pune**)")
    if not days:
        needed.append("number of days (e.g., **3**)")
    if budget is None:
        needed.append("budget per night in ₹ (e.g., **5000**)")
    if needed:
        if len(needed) == 3:
            return "Could you share your **destination**, **days**, and **budget per night (₹)**?"
        if len(needed) == 2:
            return f"Could you share your **{needed[0]}** and **{needed[1]}**?"
        return f"Could you share your **{needed[0]}**?"
    return None

if user_input:
    user_text = user_input.strip()
    st.session_state["messages"].append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # If user wants to end/reset, clear trip and acknowledge, but keep chat open
    if user_text.lower() in {"exit", "quit", "bye"}:
        goodbye = "Got it—ending this trip planning. You can start a new one anytime! ✈️🙂"
        st.session_state["messages"].append({"role": "assistant", "content": goodbye})
        with st.chat_message("assistant"):
            st.markdown(goodbye)

        # reset trip data for next conversation
        st.session_state["trip"] = {
            "destination": None,
            "days": None,
            "budget_per_night": None,
            "interests": None,
            "hotels_context": [],
        }
    else:
        # Parse input and update trip
        parsed = parse_user_message(user_text)
        trip = st.session_state["trip"]

        if parsed.get("destination"):
            trip["destination"] = parsed["destination"]
        if parsed.get("days") is not None:
            try:
                trip["days"] = int(parsed["days"])
            except Exception:
                pass
        if parsed.get("budget_per_night") is not None:
            try:
                trip["budget_per_night"] = int(parsed["budget_per_night"])
            except Exception:
                pass
        if parsed.get("interests"):
            trip["interests"] = parsed["interests"]

        # Ask for ALL essentials: destination + days + budget/night
        prompt_q = ask_for_missing(trip["destination"], trip["days"], trip["budget_per_night"])
        if prompt_q:
            st.session_state["messages"].append({"role": "assistant", "content": prompt_q})
            with st.chat_message("assistant"):
                st.markdown(prompt_q)
        else:
            # We have essentials
            dest = trip["destination"]
            days = trip["days"]
            budget = trip["budget_per_night"]  # now guaranteed an int
            interests = trip["interests"] or "sightseeing, local food"

            # Filter hotels by destination + budget
            work_chat = df.copy()
            if "location" in work_chat.columns and dest:
                work_chat = work_chat[
                    work_chat["location"].astype(str).str.contains(dest, case=False, na=False)
                ]
            if "price" in work_chat.columns:
                work_chat = work_chat[work_chat["price"].fillna(10**9) <= float(budget)]

            # Rank hotels (robust guard)
            if len(work_chat) == 0:
                hotel_block = (
                    "**No hotels found** with those constraints. "
                    "Try increasing budget or changing location."
                )
                hotels_context = []
            else:
                try:
                    idx = build_index(
                        work_chat,
                        text_cols=[
                            c for c in ["name", "description", "amenities", "location"]
                            if c in work_chat.columns
                        ],
                    )
                    query_text = f"{dest} {interests}".strip()
                    ranked = search(idx, query_text, top_k=min(5, len(work_chat)))
                except Exception:
                    ranked = work_chat.copy()
                    ranked["score"] = 0.0

                # Build hotel block (top 5)
                top_n = min(5, len(ranked))
                lines = []
                for i in range(top_n):
                    name = str(ranked.iloc[i].get("name", "")).strip()
                    loc = str(ranked.iloc[i].get("location", "")).strip()
                    price_val = ranked.iloc[i].get("price", "")
                    price_txt = f"₹{int(float(price_val))}" if str(price_val).strip() not in ["", "nan"] else "NA"
                    rating_txt = ranked.iloc[i].get("rating", "NA")
                    lines.append(f"{i+1}. {name} — {loc} — {price_txt} — ⭐ {rating_txt}")
                hotel_block = "**Top Hotels (within your budget):**\n\n" + ("\n".join(lines) if lines else "No matches")

                # Hotel context for itinerary
                hotels_context = [
                    " - ".join(
                        [
                            str(ranked.iloc[i].get("name", "")).strip(),
                            str(ranked.iloc[i].get("location", "")).strip(),
                        ]
                    ).strip(" -")
                    for i in range(top_n)
                ]

            # Save context
            trip["hotels_context"] = hotels_context

            # Budget level bucketing (we HAVE budget now)
            budget_level = (
                "budget" if budget <= 3000
                else "mid" if budget <= 7000
                else "premium"
            )

            # Generate itinerary (locked to one city)
            try:
                plan = generate_itinerary(
                    destination=dest,
                    days=int(days),
                    budget_level=budget_level,
                    interests=interests,
                    hotels_context=hotels_context,
                    lock_single_city=True,
                )
            except Exception as e:
                plan = f"_Itinerary generation error: {e}_"

            reply = f"""**Trip Details**
- Destination: **{dest}**
- Days: **{days}**
- Budget/night: **₹{budget}**
- Interests: **{interests}**

{hotel_block}

**Suggested {days}-Day Itinerary**
{plan}

You can refine: “make it 4 days”, “increase budget to 7000”, “switch city”, “focus on museums” or type **exit** to start a new trip."""
            st.session_state["messages"].append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)
