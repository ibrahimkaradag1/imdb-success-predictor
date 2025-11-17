# IMDb Movie Success Prediction

This project is a continuation of my **IMDb Movies Dataset Analysis**.  
Here, I build a **classification model** that predicts whether a movie is likely to be a "successful" title based on its metadata (year, certificate, duration, genres, and stars) with an accuracy of **%84**.
IMDB datasets are generally noisy so I believe that it's a decent accuracy to achieve.
---

## Project Overview

- **Goal:** Predict if a movie is "successful" based on its IMDb information.
- **Success definition:**  
  A movie is labeled as `1` (successful) if its rating is at least 6.0; otherwise `0`.
- **Stack used:**
  - Python (pandas, numpy, scikit-learn)
  - RandomForestClassifier for classification
  - MultiLabelBinarizer and OneHotEncoder for feature encoding

This project shows:
- Data merging and feature engineering from two related files
- Handling multi-label features (genres, cast members)
- Building and evaluating a machine learning classifier

---

## Data

Two files are used:

1. `IMDB.csv`  
   - Columns: `title, year, certificate, duration, genre, rating, description, stars, votes`
   - Contains raw metadata including `stars` as a list-like string.

2. `imdb_clean.csv`  
   - Columns: `title, content_type, year, certificate, duration, genre, rating, votes`
   - Cleaner and normalized version with a `content_type` column.
   - Used to filter only **movies** (`content_type == "Movie"`).

The files are merged on the `title` column to bring `stars` into the cleaned dataset.

---

## Feature Engineering

From the merged DataFrame:

- Keep only **movies** (`content_type == "Movie"`).
- Columns used:
  - **Numeric:** `year`, `duration`
  - **Categorical:** `certificate`
  - **Multi-label text:** `genre`, `stars`

### Genres

- The `genre` column is split on `", "` into a list of genres.
- `MultiLabelBinarizer` is used to one-hot encode all genres into separate columns.

### Stars (Actors)

- The `stars` column is cleaned using `ast.literal_eval` when possible, otherwise split by comma.
- Trailing commas and whitespace are removed.
- `MultiLabelBinarizer` is used again to one-hot encode actors into `star_<name>` columns.

### Target Variable

```python
y = (model_base['rating'] >= 6).astype(int)
