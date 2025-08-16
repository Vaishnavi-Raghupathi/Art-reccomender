# Art Recommender

A lightweight, end-to-end hybrid recommender system that learns user preferences over artworks using metadata from the WikiArt dataset. It combines collaborative signals (user–item interactions) with content features (artist, style, genre) via embeddings and a small MLP, and serves recommendations through a Streamlit UI.

---

## Features
- Fast dataset streaming from WikiArt metadata (titles not required)  
- Synthetic implicit feedback generation (click, like, purchase)  
- Hybrid modeling:
  - User and item embeddings  
  - Content embeddings: artist, style, genre  
  - MLP to predict normalized preference scores  
- Early stopping on validation loss  
- Streamlit app for model training and interactive recommendation  
- Default configuration is lightweight (100 artworks) for quick runs  

---

## Project Structure
**`hybrid_recommender.py`**
- Data loading and preprocessing (`load_wikiart`)  
- Interaction simulation (`simulate_interactions`)  
- TensorDataset construction (`make_dataset`)  
- `HybridRecommender` model (PyTorch)  
- Training loop with early stopping (`train_model`)  
- Inference helper (`recommend`)  

**`app.py`**
- Streamlit front-end  
- Caching for data and model  
- Controls for users, artworks, embedding dim, epochs  
- UI to train and request recommendations  

---

## Installation
### Prerequisites
- Python 3.9–3.11 recommended  

### Install dependencies
```bash
pip install -r requirements.txt
