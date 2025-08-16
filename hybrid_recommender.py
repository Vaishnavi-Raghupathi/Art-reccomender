import logging
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# data
def load_wikiart(max_samples: int = 100) -> pd.DataFrame:
    """
    Stream-load WikiArt metadata and encode categorical columns.
    Default max_samples=100 for fast runs.
    """
    rows = []
    for i, rec in enumerate(load_dataset("huggan/wikiart", split="train", streaming=True)):
        if i >= max_samples:
            break
        rows.append({"artist": rec["artist"], "genre": rec["genre"], "style": rec["style"]})

    df = pd.DataFrame(rows)
    df["art_id"] = df.index  # 0..N-1 contiguous

    for col in ["artist", "style", "genre"]:
        df[f"{col}_id"] = LabelEncoder().fit_transform(df[col].astype(str))

    logger.info("Loaded %d artworks.", len(df))
    return df


def simulate_interactions(df: pd.DataFrame, n_users: int = 200) -> pd.DataFrame:
    """
    Simulate implicit interactions: click=1, like=2, purchase=5.
    """
    rng = np.random.default_rng()
    users = [f"user_{i}" for i in range(n_users)]
    val_map = {"click": 1, "like": 2, "purchase": 5}
    rows = []

    for u in users:
        n_events = rng.integers(10, 31)  # 10-30 events
        sample_df = df.sample(n_events, replace=True, random_state=rng)
        for _, art in sample_df.iterrows():
            evt = rng.choice(list(val_map), p=[0.6, 0.3, 0.1])
            rows.append(
                {
                    "user_id": u,
                    "art_id": int(art.art_id),
                    "interaction": val_map[evt],
                    "artist_id": int(art.artist_id),
                    "style_id": int(art.style_id),
                    "genre_id": int(art.genre_id),
                }
            )

    inter = pd.DataFrame(rows)
    inter["user_idx"] = inter["user_id"].map({u: i for i, u in enumerate(users)})
    inter["item_idx"] = inter["art_id"]  # already contiguous
    logger.info("Generated %d interactions.", len(inter))
    return inter


def make_dataset(inter: pd.DataFrame) -> TensorDataset:
    """
    Create a TensorDataset with strict ordering:
    (user_idx, item_idx, artist_id, style_id, genre_id, score)
    """
    to_long = lambda col: torch.as_tensor(inter[col].values, dtype=torch.long)
    scores = torch.as_tensor(inter["interaction"].values / 5.0, dtype=torch.float)
    dataset = TensorDataset(
        to_long("user_idx"),
        to_long("item_idx"),
        to_long("artist_id"),
        to_long("style_id"),
        to_long("genre_id"),
        scores,
    )
    return dataset

# model
class HybridRecommender(nn.Module):
    """
    item_vec = item + artist + style + genre embeddings
    concat with user embedding -> MLP -> score
    """
    def __init__(self, n_users, n_items, n_artists, n_styles, n_genres, emb_dim=20):
        super().__init__()
        # Dense embeddings (no sparse=True) to avoid SparseAdam complexity
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.artist_emb = nn.Embedding(n_artists, emb_dim)
        self.style_emb = nn.Embedding(n_styles, emb_dim)
        self.genre_emb = nn.Embedding(n_genres, emb_dim)

        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, user_idx, item_idx, artist_idx, style_idx, genre_idx):
        u = self.user_emb(user_idx)
        iv = (
            self.item_emb(item_idx)
            + self.artist_emb(artist_idx)
            + self.style_emb(style_idx)
            + self.genre_emb(genre_idx)
        )
        return self.mlp(torch.cat([u, iv], dim=1)).squeeze()

# training
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 3,
    lr: float = 1e-3,
    patience: int = 2,
) -> nn.Module:
    """
    Standard Adam training with early stopping on validation MSE.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    epochs_no_improve = 0

    for ep in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for user_idx, item_idx, artist_idx, style_idx, genre_idx, y in train_loader:
            user_idx, item_idx, artist_idx, style_idx, genre_idx, y = [
                t.to(device) for t in (user_idx, item_idx, artist_idx, style_idx, genre_idx, y)
            ]
            opt.zero_grad()
            pred = model(user_idx, item_idx, artist_idx, style_idx, genre_idx)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for user_idx, item_idx, artist_idx, style_idx, genre_idx, y in val_loader:
                user_idx, item_idx, artist_idx, style_idx, genre_idx, y = [
                    t.to(device) for t in (user_idx, item_idx, artist_idx, style_idx, genre_idx, y)
                ]
                pred = model(user_idx, item_idx, artist_idx, style_idx, genre_idx)
                val_loss += loss_fn(pred, y).item()
        val_loss /= len(val_loader)

        logging.info("Epoch %d/%d  train=%.4f  val=%.4f", ep + 1, epochs, train_loss, val_loss)

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logging.info("Early stopping.")
                break

    return model

# recommend
@torch.inference_mode()
def recommend(model: nn.Module, user_idx: int, df: pd.DataFrame, top_k: int = 5) -> List[Dict]:
    """
    Score all items for a single user and return top_k items.
    """
    device = next(model.parameters()).device
    n_items = len(df)
    user = torch.full((n_items,), user_idx, dtype=torch.long, device=device)
    scores = model(
        user,
        torch.arange(n_items, device=device, dtype=torch.long),
        torch.as_tensor(df["artist_id"].values, device=device, dtype=torch.long),
        torch.as_tensor(df["style_id"].values, device=device, dtype=torch.long),
        torch.as_tensor(df["genre_id"].values, device=device, dtype=torch.long),
    )
    top_scores, top_indices = torch.topk(scores, top_k)
    recs: List[Dict] = []
    for idx, sc in zip(top_indices.tolist(), top_scores.tolist()):
        row = df.iloc[idx]
        recs.append(
            {
                "artist": row["artist"],
                "style": row["style"],
                "genre": row["genre"],
                "score": round(float(sc), 4),
            }
        )
    return recs
