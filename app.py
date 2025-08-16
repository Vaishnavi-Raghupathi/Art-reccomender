"""
Streamlit front-end for the Hybrid Art-Recommender.
Run:  streamlit run app.py
"""

import logging

import pandas as pd
import streamlit as st
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from hybrid_recommender import (
    load_wikiart,
    simulate_interactions,
    make_dataset,
    HybridRecommender,
    train_model,
    recommend,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
st.set_page_config(page_title="Art Recommender", layout="wide")

# Sidebar config
st.sidebar.title("Configuration")
n_users = st.sidebar.slider("Number of users", 100, 500, 200)
max_art = st.sidebar.slider("Number of artworks", 100, 2_000, 100)  # default 100
emb_dim = st.sidebar.slider("Embedding dimension", 10, 50, 20)
epochs = st.sidebar.slider("Training epochs", 1, 5, 3)

# Cache data
@st.cache_data(show_spinner=False)
def cached_data(max_art, n_users):
    df = load_wikiart(max_art)
    inter_df = simulate_interactions(df, n_users)
    dataset = make_dataset(inter_df)
    return df, inter_df, dataset

# Cache model; ignore unhashable args by leading underscore
@st.cache_resource(show_spinner=False, max_entries=3)
def cached_model(_dataset, _inter_df, emb_dim, epochs):
    train_idx, val_idx = train_test_split(range(len(_dataset)), test_size=0.2, random_state=42)
    train_loader = DataLoader(Subset(_dataset, train_idx), batch_size=512, shuffle=True)
    val_loader = DataLoader(Subset(_dataset, val_idx), batch_size=512)

    model = HybridRecommender(
        n_users=_inter_df["user_idx"].nunique(),
        n_items=_inter_df["item_idx"].nunique(),
        n_artists=_inter_df["artist_id"].nunique(),
        n_styles=_inter_df["style_id"].nunique(),
        n_genres=_inter_df["genre_id"].nunique(),
        emb_dim=emb_dim,
    )
    return train_model(model, train_loader, val_loader, epochs=epochs)

# UI
st.title("🎨 Hybrid Art-Recommender")

if st.button("Load data & train model"):
    with st.spinner("Loading data..."):
        df, inter_df, dataset = cached_data(max_art, n_users)

    with st.spinner("Training model..."):
        model = cached_model(_dataset=dataset, _inter_df=inter_df, emb_dim=emb_dim, epochs=epochs)

    st.session_state["model"] = model
    st.session_state["df"] = df
    st.session_state["inter_df"] = inter_df
    st.success("Model ready!")

if "model" in st.session_state:
    model = st.session_state["model"]
    df = st.session_state["df"]
    inter_df = st.session_state["inter_df"]

    st.header("Get personalised recommendations")
    user_id = st.selectbox("Select user", sorted(inter_df["user_id"].unique()))
    top_k = st.slider("Number of recommendations", 1, 10, 5)

    if st.button("Recommend"):
        u_idx = int(user_id.split("_")[1])
        with torch.inference_mode():
            recs = recommend(model, u_idx, df, top_k)
        st.subheader(f"Top {top_k} artworks for {user_id}")
        st.table(pd.DataFrame(recs))

        st.subheader("User interaction history")
        st.dataframe(
            inter_df.loc[inter_df["user_id"] == user_id].drop(columns=["user_idx", "item_idx"])
        )
