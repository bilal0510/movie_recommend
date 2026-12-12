"""User-based collaborative filtering for a pair of viewers."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).with_name("data")


def load_ratings():
    ratings = pd.read_csv(DATA / "ratings.csv")
    return ratings.pivot(index="userId", columns="movieId", values="rating")


def build_model(ratings):
    # Keep movies with enough votes for a meaningful community average.
    movies = ratings.loc[:, ratings.count() >= 50]
    # Subtract each user's usual rating so generous and strict users are comparable.
    centered = movies.sub(movies.mean(axis=1), axis=0).fillna(0)
    lengths = (centered ** 2).sum(axis=1) ** 0.5
    normalized = centered.div(lengths.replace(0, 1), axis=0)
    return movies, normalized


def predict(model, profile):
    """Estimate ratings using the 30 most similar viewers."""
    movies, normalized = model
    averages = movies.mean()
    preferences = profile - profile.mean()
    length = (preferences ** 2).sum() ** 0.5
    if length == 0:
        return pd.DataFrame({"rating": averages, "votes": 0, "offset": 0.0})

    # The dot product of two unit vectors equals their cosine similarity.
    similarity = normalized[profile.index] @ (preferences / length)
    neighbors = similarity[similarity > 0].nlargest(30)
    votes = movies.loc[neighbors.index]

    # One extra vote at the community average reduces the effect of sparse votes.
    weighted_sum = votes.mul(neighbors, axis=0).sum()
    weight = votes.notna().mul(neighbors, axis=0).sum()
    rating = (weighted_sum + averages) / (weight + 1)
    # Adjust for a strict or generous viewer. Five neutral votes shrink this offset.
    offset = (profile - averages[profile.index]).sum() / (len(profile) + 5)
    rating = (rating + offset).clip(0.5, 5)
    return pd.DataFrame({"rating": rating, "votes": votes.count(), "offset": offset})


def group_score(a, b, balance):
    average = (a + b) / 2
    lower = pd.concat([a, b], axis=1).min(axis=1)
    return (1 - balance) * average + balance * lower
