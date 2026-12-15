"""Compare group ranking rules on ratings hidden from the model."""

from itertools import combinations

import pandas as pd

from download_data import DATA, DataError
from recommend import (
    build_model, genre_features, group_score, load_ratings, predict,
    ranking_scores,
)


def evaluate(seed):
    ratings = load_ratings()
    test = ratings.sample(frac=0.2, random_state=seed)
    model = build_model(ratings.drop(test.index))
    averages = model[0].mean()

    # Reserve the same ten profile slots for every profile-size experiment.
    profiles = {}
    hidden = {}
    for user, row in test[averages.index].iterrows():
        known = row.dropna()
        if len(known) < 20:
            continue
        profiles[user] = known.sample(10, random_state=user)
        hidden[user] = known.drop(profiles[user].index)

    actual = pd.DataFrame(hidden)

    def mae(estimates):
        errors = actual.sub(estimates, axis=0).abs()
        return round(errors.sum().sum() / actual.count().sum(), 4)

    print("Mean absolute error in stars")
    print("Community:", mae(averages))
    print("Profile size | Neighbors | Minimum shared | MAE")
    settings = [(5, 30, m) for m in (1, 2, 3)]
    settings += [(5, k, 3) for k in (10, 20, 50)]
    settings += [(n, 30, 3) for n in (3, 10)]
    for size, count, minimum in settings:
        estimates = {
            user: predict(model, profile.head(size), count, minimum)["rating"]
            for user, profile in profiles.items()
        }
        print(size, count, minimum, mae(pd.DataFrame(estimates)), sep=" | ")
        if (size, count, minimum) == (5, 30, 3):
            predictions = estimates

    catalog = pd.read_csv(DATA / "movies.csv", index_col="movieId")
    genres = genre_features(catalog.loc[averages.index])
    matches = {
        user: ranking_scores(predicted, averages, profiles[user].head(5), genres)
        for user, predicted in predictions.items()
    }
    results = []
    pairs = 0
    for a, b in combinations(hidden, 2):
        shared = hidden[a].index.intersection(hidden[b].index)
        if len(shared) < 10:
            continue
        pairs += 1
        first = predictions[a][shared]
        second = predictions[b][shared]
        scores = {
            "Community": averages[shared],
            "Average": (first + second) / 2,
            "Balance 70%": group_score(first, second, 0.7),
            "Balance 50%": group_score(first, second, 0.5),
            "Minimum": group_score(first, second, 1),
            "App match 70%": group_score(matches[a][shared], matches[b][shared], 0.7),
        }
        for rule, score in scores.items():
            movie = score.idxmax()
            x, y = hidden[a][movie], hidden[b][movie]
            results.append({
                "Rule": rule,
                "Both rated 4+": min(x, y) >= 4,
                "Lower rating": min(x, y),
                "Mean rating": (x + y) / 2,
            })

    print(f"{pairs} pairs from {len(hidden)} eligible viewers")
    print(pd.DataFrame(results).groupby("Rule").mean().round(4))


if __name__ == "__main__":
    try:
        for seed in [42, 7]:
            print(f"\nSplit {seed}")
            evaluate(seed)
    except DataError as exc:
        raise SystemExit(str(exc))
