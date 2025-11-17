import pandas as pd
import numpy as np
import ast

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

raw = pd.read_csv("IMDB.csv")
clean = pd.read_csv("imdb_clean.csv")

clean_movies = clean[clean["content_type"] == "Movie"]
raw_useful = raw[['title', 'stars']]

df = clean_movies.merge(raw_useful, on="title", how="left")
df['genre'] = df['genre'].str.split(', ')

mlb_genre = MultiLabelBinarizer()
genre_df = pd.DataFrame(mlb_genre.fit_transform(df['genre']), columns=mlb_genre.classes_)

df = df.reset_index(drop=True)
genre_df = genre_df.reset_index(drop=True)

def parse_stars(value):
    if pd.isna(value):
        return []
    try:
        lst = ast.literal_eval(value)
        return [s.strip().strip(',') for s in lst if isinstance(s, str)]
    except:
        return [s.strip() for s in str(value).split(',') if s.strip()]

df['stars_list'] = df['stars'].apply(parse_stars)

mlb_stars = MultiLabelBinarizer()
stars_full = pd.DataFrame(
    mlb_stars.fit_transform(df['stars_list']),
    columns=[f"star_{s}" for s in mlb_stars.classes_]
)

actor_counts = stars_full.sum(axis=0).sort_values(ascending=False)
top_actors = actor_counts.head(50).index
stars_df = stars_full[top_actors].reset_index(drop=True)

def simplify_cert(cert):
    rare = ["Not Rated", "Approved", "Unrated", "Passed"]
    return "Other" if cert in rare else cert

df["certificate"] = df["certificate"].apply(simplify_cert)

model_base = df[['year', 'certificate', 'duration', 'rating', 'votes']].copy()
model_base = model_base.dropna(subset=['year', 'duration', 'rating', 'votes'])

model_base["votes_norm"] = model_base["votes"] / (2025 - model_base["year"] + 1)

valid_idx = model_base.index
genre_df = genre_df.loc[valid_idx].reset_index(drop=True)
stars_df = stars_df.loc[valid_idx].reset_index(drop=True)
model_base = model_base.reset_index(drop=True)

cert_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
cert_encoded = cert_encoder.fit_transform(model_base[['certificate']])
cert_df = pd.DataFrame(cert_encoded, columns=cert_encoder.get_feature_names_out(['certificate']))

X_full = pd.concat(
    [
        model_base[['year', 'duration', 'votes', 'votes_norm']],
        cert_df,
        genre_df,
        stars_df
    ],
    axis=1
)

y = ((model_base['rating'] >= 6) & (model_base['votes'] >= 1000)).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_full, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Classification report:\n", classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
