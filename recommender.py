import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def _prepare_text_series(df: pd.DataFrame, text_cols=None) -> pd.Series:
    """
    Build a safe text series for TF-IDF:
    - Uses available columns among name/description/amenities/location
    - Falls back to 'name' or synthetic tokens if needed
    - Ensures no empty strings for all rows
    """
    candidate_cols = ["name", "description", "amenities", "location"]

    if text_cols is None:
        cols = [c for c in candidate_cols if c in df.columns]
    else:
        cols = [c for c in text_cols if c in df.columns]

    if cols:
        s = (
            df[cols]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
        )
    elif "name" in df.columns:
        s = df["name"].fillna("").astype(str)
    else:
        # final fallback: synthetic tokens
        s = pd.Series([f"hotel_{i}" for i in range(len(df))], index=df.index)

    s = s.str.replace(r"\s+", " ", regex=True).str.strip()

    # if everything empty, fallback to name or synthetic again
    if (s.str.len() == 0).all():
        if "name" in df.columns:
            s = df["name"].fillna("").astype(str).str.strip()
        # if still empty, fill with a dummy token
        if (s.str.len() == 0).all():
            s = pd.Series(["hotel"] * len(df), index=df.index)

    return s

def build_index(df: pd.DataFrame, text_cols=None):
    df = df.copy()

    texts = _prepare_text_series(df, text_cols=text_cols)

    # Use no stop_words to avoid empty-vocab surprises on small/odd corpora
    vectorizer = TfidfVectorizer(stop_words=None)

    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        # As a last resort, ensure every row has at least one token
        texts = texts.mask(texts.str.len() == 0, other="hotel")
        vectorizer = TfidfVectorizer(stop_words=None)
        matrix = vectorizer.fit_transform(texts)

    df["_text"] = texts
    return {"vectorizer": vectorizer, "matrix": matrix, "df": df}

def search(index, query, top_k=3):
    vec = index["vectorizer"]
    mat = index["matrix"]
    df = index["df"]

    q = (query or "").strip()
    if not q:
        # Empty query → give neutral scores, return top_k rows as-is
        out = df.copy()
        out["score"] = 0.0
        return out.head(top_k)

    q_vec = vec.transform([q])
    sims = cosine_similarity(q_vec, mat).ravel()
    out = df.copy()
    out["score"] = sims
    return out.sort_values("score", ascending=False).head(top_k)
