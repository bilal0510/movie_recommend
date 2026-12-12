"""Compare group ranking rules on ratings hidden from the model."""

from itertools import combinations

import pandas as pd

from recommend import build_model, group_score, load_ratings, predict


def evaluate(seed):
    ratings = load_ratings()
    test = ratings.sample(frac=0.2, random_state=seed)
    model = build_model(ratings.drop(test.index))
    averages = model[0].mean()

    # Each test viewer supplies five ratings. Hide the rest for scoring.
    predictions = {}
    hidden = {}
    for user, row in test[averages.index].iterrows():
        known = row.dropna()
        if len(known) < 15:
            continue
        profile = known.sample(5, random_state=user)
        predictions[user] = predict(model, profile)["rating"]
        hidden[user] = known.drop(profile.index)

    # Compare prediction errors on exactly the same hidden ratings.
    actual = pd.DataFrame(hidden)
    community_error = actual.sub(averages, axis=0).abs()
    model_error = (actual - pd.DataFrame(predictions)).abs()
    print("Mean absolute error in stars")
    print("Community:", round(community_error.sum().sum() / actual.count().sum(), 4))
    print("Neighbors:", round(model_error.sum().sum() / actual.count().sum(), 4))

    results = []
    for a, b in combinations(hidden, 2):
        shared = hidden[a].index.intersection(hidden[b].index)
        if len(shared) < 10:
            continue
        first = predictions[a][shared]
        second = predictions[b][shared]
        scores = {
            "Community": averages[shared],
            "Average": (first + second) / 2,
            "Balanced": group_score(first, second, 0.5),
            "Minimum": group_score(first, second, 1),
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

    print(f"{len(results) // 4} pairs from {len(hidden)} eligible viewers")
    print(pd.DataFrame(results).groupby("Rule").mean().round(4))


if __name__ == "__main__":
    for seed in [42, 7]:
        print(f"\nSplit {seed}")
        evaluate(seed)
