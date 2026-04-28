# Data Directory

This directory contains all datasets, trained model artifacts, and caches used by HotelAI. Most files are **not tracked by git** due to their size (~20 GB total). This README explains what each directory contains, how to obtain the data, and how to regenerate processed files.

## Directory Structure

```
data/
├── raw/                    # Original merged datasets (~692 MB)
├── collected/              # Source data collection artifacts (~12 GB)
├── processed/              # Cleaned CSVs, topic maps, SQLite caches (~3.7 GB)
├── pickles/                # Serialized models and vectorizers (~785 MB)
├── backup/                 # Data backups (~2.2 GB)
└── README.md               # This file
```

## Data Sources

The project uses hotel reviews from three sources, totaling ~252,000 reviews across 24 US states and Canadian provinces:

### TripAdvisor

Hotel reviews with metadata (hotel name, location, star ratings). The raw data is scraped and processed in `data/collected/Other_hotel_reviews/TripAdvisor.ipynb`.

**Files produced:**
- `raw/tripadvisor_hotel_reviews.csv` — Full review text with hotel metadata
- `raw/tripadvisor_review_stars.csv` — Review text with star ratings

### Yelp

Hotel reviews extracted from the Yelp Academic Dataset (JSON format). The raw JSON files are in `data/collected/Yelp JSON/yelp_dataset/` and processed into CSV format.

**Files produced:**
- `raw/yelp_hotel_reviews.csv` — Full review text with hotel metadata
- `raw/yelp_review_stars.csv` — Review text with star ratings

### Combined Dataset

The preprocessing notebook merges TripAdvisor and Yelp data into a single dataset:
- `raw/hotel_review_stars.csv` — Merged reviews with star ratings from all sources

## Data Pipeline

The data flows through four ordered notebooks that must be run sequentially:

```
collected/                          raw/                        processed/              pickles/
┌──────────────┐              ┌──────────────┐            ┌──────────────┐       ┌──────────────┐
│ TripAdvisor  │──┐           │ tripadvisor_ │            │ hotel_       │       │ tfidf.pickle │
│ Yelp JSON    │  ├──merge──▶ │ yelp_        │──notebook──▶ reviews.csv  │──nb──▶│ slog_model   │
│ Kaggle       │──┘           │ hotel_review │   01       │ hotel_review │  02   │ smnb_model   │
└──────────────┘              │ _stars.csv   │            │ _stars.csv   │       │ smlp_model   │
                              └──────────────┘            └──────┬───────┘       └──────────────┘
                                                                 │
                                                          ┌──────┴───────┐       ┌──────────────┐
                                                          │ aspect_      │       │ aspect_      │
                                                          │ reviews.csv  │◀──nb──│ centroids    │
                                                          │              │  03   │ aspect_model │
                                                          └──────┬───────┘       └──────────────┘
                                                                 │
                                                          ┌──────┴───────┐       ┌──────────────┐
                                                          │ topic maps   │       │ topic models │
                                                          │ atopic_map   │◀──nb──│ atopic_model │
                                                          │ ptopic_map   │  04   │ ptopic_model │
                                                          │ ntopic_map   │       │ ntopic_model │
                                                          └──────────────┘       └──────────────┘
```

### Step 1: Preprocessing (`01_preprocess_data.ipynb`)

**Input:** Raw CSVs from `raw/`

**Processing:**
1. Merge TripAdvisor and Yelp datasets
2. Language detection — filter for English reviews only
3. Sentence segmentation using spaCy
4. Text normalization (contractions, spell correction, negation handling)
5. Text cleansing (lemmatization, stopword removal, bigram extraction)
6. Select top 10 longest reviews per hotel for the web app sample

**Output:**
- `processed/hotel_reviews.csv` (~1.1 GB) — Full processed dataset
- `processed/hotel_review_stars.csv` (~1.1 GB) — Processed reviews with star ratings
- `pickles/sample_select_top10.pickle` (~21 MB) — Web app dropdown data
- `pickles/cleansed_sentences.pickle` (~180 MB) — Preprocessed sentence collections
- `pickles/normalized_sentences.pickle` (~187 MB) — Normalized sentence collections
- `processed/spell_cache.sqlite` — Spell correction cache

### Step 2: Sentiment Analysis (`02_sentiment_analysis.ipynb`)

**Input:** `processed/hotel_review_stars.csv`

**Processing:**
1. TF-IDF vectorization of cleansed text
2. Train Logistic Regression, Multinomial Naive Bayes, and MLP classifiers
3. Evaluate and select best models

**Output:**
- `pickles/tfidf.pickle` (~4.8 MB) — Fitted TF-IDF vectorizer
- `pickles/slog_model.pickle` (~4.5 MB) — Logistic Regression model (primary)
- `pickles/smnb_model.pickle` (~9.1 MB) — Naive Bayes model
- `pickles/smlp_model.pickle` (~219 MB) — MLP model

### Step 3: Aspect Mining (`03_aspect_mining.ipynb`)

**Input:** `processed/hotel_review_stars.csv`, `pickles/cleansed_sentences.pickle`

**Processing:**
1. Train Word2Vec embeddings on hotel review corpus
2. Compute centroid vectors for each aspect category
3. Classify sentences into aspects and build aspect review dataset

**Output:**
- `pickles/aspect_centroids.pickle` (~5 KB) — Aspect centroid vectors
- `processed/aspect_reviews.csv` (~1.4 GB) — Reviews with aspect assignments
- `models/aspect_model.pickle` (~34 MB) — Trained Word2Vec model

### Step 4: Topic Modeling (`04_text_prediction.ipynb`)

**Input:** `processed/hotel_review_stars.csv`, `processed/aspect_reviews.csv`

**Processing:**
1. Train NMF topic models on all, positive, and negative reviews
2. Generate human-readable topic labels using Qwen3-0.6B LLM
3. Create topic ID → label mappings

**Output:**
- `pickles/atopic_model.pickle` (~42 MB) — NMF model (all reviews)
- `pickles/ptopic_model.pickle` (~42 MB) — NMF model (positive reviews)
- `pickles/ntopic_model.pickle` (~42 MB) — NMF model (negative reviews)
- `processed/atopic_map.csv` (~5 KB) — Topic labels (all) ✅ **tracked in git**
- `processed/ptopic_map.csv` (~6 KB) — Topic labels (positive) ✅ **tracked in git**
- `processed/ntopic_map.csv` (~6 KB) — Topic labels (negative) ✅ **tracked in git**
- `processed/topic_cache.sqlite` — LLM topic generation cache

## Files Required by the Web App

The Flask web app (`app/app.py`) needs these files at startup:

| File | Size | Purpose |
|------|------|---------|
| `pickles/sample_select_top10.pickle` | 21 MB | Dropdown data (State → City → Hotel → Review) |
| `pickles/tfidf.pickle` | 4.8 MB | TF-IDF vectorizer for sentiment analysis |
| `pickles/slog_model.pickle` | 4.5 MB | Logistic Regression sentiment classifier |
| `pickles/aspect_centroids.pickle` | 5 KB | Aspect centroid vectors |
| `pickles/atopic_model.pickle` | 42 MB | NMF topic model (all reviews) |
| `pickles/ptopic_model.pickle` | 42 MB | NMF topic model (positive) |
| `pickles/ntopic_model.pickle` | 42 MB | NMF topic model (negative) |
| `processed/atopic_map.csv` | 5 KB | Topic ID → label mapping (all) |
| `processed/ptopic_map.csv` | 6 KB | Topic ID → label mapping (positive) |
| `processed/ntopic_map.csv` | 6 KB | Topic ID → label mapping (negative) |
| `processed/spell_cache.sqlite` | varies | Spell correction cache (auto-created) |
| `processed/topic_cache.sqlite` | varies | LLM topic cache (auto-created) |

The `models/` directory also needs the Qwen3-0.6B LLM and the aspect model. See `models/README.md` for setup.

### The `sample_select_top10.pickle` File

This is the key file that powers the web app's "Analyze a Review" page. It's a nested dictionary:

```
State → City → Hotel → Review_Id → {
    "Review_Text": "original review text...",
    "Review_Sentences": ["sentence 1", "sentence 2", ...],
    "Cleansed_Text": "preprocessed text...",
    "Stars": 4
}
```

It contains the top 10 longest reviews per hotel, limited to the top 10 cities and hotels per state. This provides a representative sample for the web UI without loading the full dataset.

**Generated by:** The final cells of `01_preprocess_data.ipynb`

## Git Tracking

Most data files are excluded from git due to size. The following are tracked:

- ✅ `processed/atopic_map.csv` — Topic labels (all reviews, ~5 KB)
- ✅ `processed/ptopic_map.csv` — Topic labels (positive, ~6 KB)
- ✅ `processed/ntopic_map.csv` — Topic labels (negative, ~6 KB)
- ✅ `data/README.md` — This file

Everything else must be regenerated by running the notebooks or obtained from the original data sources.

## Regenerating Data

To regenerate all processed data and models from scratch:

```bash
# 1. Place raw data files in data/raw/
#    - tripadvisor_hotel_reviews.csv
#    - tripadvisor_review_stars.csv
#    - yelp_hotel_reviews.csv
#    - yelp_review_stars.csv
#    - hotel_review_stars.csv

# 2. Run notebooks in order
jupyter notebook src/hotelai/notebooks/01_preprocess_data.ipynb
jupyter notebook src/hotelai/notebooks/02_sentiment_analysis.ipynb
jupyter notebook src/hotelai/notebooks/03_aspect_mining.ipynb
jupyter notebook src/hotelai/notebooks/04_text_prediction.ipynb

# 3. Download the LLM (needed for notebook 04)
huggingface-cli download Qwen/Qwen3-0.6B --local-dir src/hotelai/models/Qwen/Qwen3-0.6B
```

The SQLite caches (`spell_cache.sqlite`, `topic_cache.sqlite`) are created automatically during processing and speed up subsequent runs.
