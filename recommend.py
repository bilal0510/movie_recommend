"""User-based collaborative filtering for a pair of viewers."""

import pandas as pd

from download_data import DATA, ensure_data


def load_ratings():
    ensure_data()
    ratings = pd.read_csv(DATA / "ratings.csv")
    return ratings.pivot(index="userId", columns="movieId", values="rating")


def normalized_rows(values):
    """Center each row and scale it to unit length for cosine similarity."""
    centered = values.sub(values.mean(axis=1), axis=0).fillna(0)
    lengths = (centered ** 2).sum(axis=1) ** 0.5
    return centered.div(lengths.replace(0, 1), axis=0)


def build_model(ratings):
    # Keep movies with enough votes for a meaningful community average.
    movies = ratings.loc[:, ratings.count() >= 50]
    return movies, normalized_rows(movies)


def predict(model, profile, neighbors_count=30, min_shared=3):
    """Estimate ratings using similar viewers with enough movies in common."""
    movies, normalized = model
    averages = movies.mean()
    preferences = profile - profile.mean()
    length = (preferences ** 2).sum() ** 0.5
    if length == 0 or len(profile) < min_shared:
        return predict_from_movies(movies, averages, profile)

    # The dot product of two unit vectors equals their cosine similarity.
    similarity = normalized[profile.index] @ (preferences / length)
    shared = movies[profile.index].count(axis=1)
    eligible = (similarity > 0) & (shared >= min_shared)
    neighbors = similarity[eligible].nlargest(neighbors_count)
    if neighbors.empty:
        return predict_from_movies(movies, averages, profile)
    votes = movies.loc[neighbors.index]

    # One extra vote at the community average reduces the effect of sparse votes.
    weighted_sum = votes.mul(neighbors, axis=0).sum()
    weight = votes.notna().mul(neighbors, axis=0).sum()
    rating = (weighted_sum + averages) / (weight + 1)
    # Adjust for a strict or generous viewer. Five neutral votes shrink this offset.
    offset = (profile - averages[profile.index]).sum() / (len(profile) + 5)
    rating = (rating + offset).clip(0.5, 5)
    return pd.DataFrame({"rating": rating, "votes": votes.count(), "offset": offset,
                         "method": "neighbors"})


def predict_from_movies(movies, averages, profile):
    """Use shared audience likes when viewer-to-viewer matching is sparse."""
    preferences = profile - 3.0
    preferences = preferences[preferences != 0]
    if preferences.empty:
        return pd.DataFrame({"rating": averages, "votes": 0, "offset": 0.0,
                             "method": "community"})

    # Correlate likes so popular films get credit only for unexpected overlap.
    audiences = normalized_rows(movies.ge(4).astype(float).T)
    similarity = audiences @ audiences.loc[preferences.index].T
    adjustment = similarity @ preferences / len(preferences)
    return pd.DataFrame({"rating": (averages + adjustment).clip(0.5, 5),
                         "votes": 0, "offset": 0.0, "method": "movies"})


def group_score(a, b, balance):
    average = (a + b) / 2
    lower = pd.concat([a, b], axis=1).min(axis=1)
    return (1 - balance) * average + balance * lower


def genre_features(catalog):
    return catalog["genres"].str.get_dummies().drop(
        columns="(no genres listed)", errors="ignore"
    ).astype(float)


def ranking_scores(predicted, averages, profile, genres):
    """Adjust a viewer's ranking for community dominance and genre fit."""
    base = predicted - 0.55 * (averages - averages.mean())
    preferences = profile[profile != 3] - 3
    if preferences.empty:
        return base

    rated = genres.loc[preferences.index]
    overlap = genres @ rated.T
    union = overlap.rsub(genres.sum(axis=1), axis=0).add(rated.sum(axis=1), axis=1)
    similarity = overlap.div(union.clip(lower=1))
    # Give genres more influence until there are enough films to match viewers.
    if len(profile) < 3:
        weights = preferences / preferences.abs().sum()
    else:
        weights = preferences / (2 * len(preferences))
    return base + 1.25 * (similarity @ weights)
