# 🎬 CineMatch — Content-Based Movie Recommender

> *"Told you'd like it." A recommendation engine that reads a movie's DNA — genre, tagline, and plot — to find its closest on-screen relatives.*

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%7C%20Cosine%20Similarity-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP%20Preprocessing-154f3c)](https://www.nltk.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🍿 What is this?

CineMatch is a **content-based movie recommendation system** built from the ground up on the [Full TMDB Movies Metadata dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) — 45,000+ films. Instead of relying on user ratings or collaborative filtering, it looks purely at *what a movie is about*: its genres, tagline, and plot overview.

Give it a title, and it returns the 10 films most similar in theme, tone, and story — no viewing history required.

```
Input:  "Jumanji"
Output: Table No. 21, Indie Game: The Movie, The Mend, Pixels, Snowed Under,
        Rhinoceros, Love Games, The Dark Angel, Ludo, Liar Game: Reborn
```

## ⚙️ How it works

The core idea: turn every movie into a **"tag" of text** (genre + tagline + overview), convert that text into numbers, and measure the distance between movies in that numeric space.

```
┌─────────────────┐     ┌──────────────────┐     ┌────────────────┐     ┌─────────────────┐
│  Raw Metadata    │ ──▶ │  Text Cleaning &  │ ──▶ │   TF-IDF        │ ──▶ │  Cosine          │
│  45,466 movies   │     │  Lemmatization    │     │   Vectorization │     │  Similarity      │
└─────────────────┘     └──────────────────┘     └────────────────┘     └─────────────────┘
  genres, tagline,        lowercase, strip           50,000-feature        rank & return
  overview, votes         punctuation, remove         sparse matrix         top-N matches
                          stopwords, lemmatize
```

**Pipeline breakdown:**

1. **Feature selection** — Trimmed the raw 24-column dataset down to `title`, `genres`, `overview`, `tagline`, `vote_average`, and `popularity`.
2. **Cleaning** — Parsed genre dictionaries out of stringified JSON, filled missing taglines/overviews, and merged genre + tagline + overview into a single `tag` field per movie.
3. **NLP preprocessing** — Lowercased text, stripped non-alphabetic characters, removed English stopwords, and applied **WordNet lemmatization** so "running," "runs," and "ran" all collapse to "run."
4. **Vectorization** — Fit a `TfidfVectorizer` (max 50,000 features) over the cleaned tags, producing a `45,466 × 50,000` sparse matrix that captures how distinctive each word is to each movie.
5. **Similarity search** — For a given title, compute **cosine similarity** between its TF-IDF vector and every other movie's, then return the top 10 nearest neighbors.
6. **Persistence** — Serialized the cleaned dataframe, title→index lookup, fitted vectorizer, and TF-IDF matrix with `joblib` so recommendations can be served instantly without retraining.

## 📁 Repository structure

```
cinematch/
├── Movies.ipynb            # End-to-end notebook: EDA → cleaning → NLP → TF-IDF → recommender
├── df.pkl                  # Cleaned, preprocessed movie dataframe
├── indices.pkl             # Title → dataframe-index lookup for O(1) title search
├── tf_idf.pkl              # Fitted TfidfVectorizer (vocabulary + IDF weights)
├── tf_idf_matrix.pkl       # Precomputed 45,466 × 50,000 TF-IDF sparse matrix
├── recomendation.pkl       # Serialized recommendation function reference
└── README.md
```

## 🧠 The recommendation function

```python
def recomendation(title, n=10):
    if title not in indices:
        return 'Movie not Available'
    idx = indices[title]
    sim_score = cosine_similarity(tf_idf_matrix[idx], tf_idf_matrix).flatten()
    sim_idx = sim_score.argsort()[::-1][1:n + 1]
    return df['title'].iloc[sim_idx]
```

Clean, dependency-light, and fast — similarity is computed on demand against the precomputed matrix, so there's no model training at inference time.

## 🚀 Getting started

```bash
git clone https://github.com/Pranamchand/cinematch.git
cd cinematch
pip install pandas numpy scikit-learn nltk joblib
```

```python
import joblib
import nltk
nltk.download('stopwords')
nltk.download('wordnet')

df = joblib.load('df.pkl')
indices = joblib.load('indices.pkl')
tf_idf_matrix = joblib.load('tf_idf_matrix.pkl')

from sklearn.metrics.pairwise import cosine_similarity

def recomendation(title, n=10):
    if title not in indices:
        return 'Movie not Available'
    idx = indices[title]
    sim_score = cosine_similarity(tf_idf_matrix[idx], tf_idf_matrix).flatten()
    sim_idx = sim_score.argsort()[::-1][1:n + 1]
    return df['title'].iloc[sim_idx]

print(recomendation("Jumanji"))
```

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| Data wrangling | `pandas`, `numpy` |
| Text preprocessing | `nltk` (stopwords, `WordNetLemmatizer`), `re` |
| Feature engineering | `scikit-learn` `TfidfVectorizer` |
| Similarity search | `scikit-learn` `cosine_similarity` |
| Model persistence | `joblib` |

## 🔭 Roadmap

- [ ] Wrap the recommender in a **FastAPI** endpoint for real-time queries
- [ ] Add a **Streamlit** front end with poster thumbnails (via TMDB API)
- [ ] Blend in `vote_average` / `popularity` as a re-ranking signal alongside content similarity
- [ ] Experiment with embeddings (e.g. Sentence-BERT) as a TF-IDF alternative
- [ ] Deploy as a public demo

## 📊 Dataset

Built on the [**Full TMDB Movies Metadata**](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) dataset — 45,466 movies with genres, overviews, taglines, and audience ratings.

## 📄 License

Released under the [MIT License](LICENSE).

---

<p align="center">Built by <a href="https://github.com/Pranamchand">Pranamchand</a> — feedback and PRs welcome ⭐</p>