# Movie Night for Two

Can two viewers find a movie they both like? This project uses **user-based
collaborative filtering** to predict two ratings, then experiments with how
to combine them. The model learns from rating patterns. Genre labels are
displayed for context and play no part in scoring.

## Run

From the project directory with Python 3.12, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The MovieLens data is included. No account or network is needed after setup.
Run `python evaluate.py` separately to reproduce the experiment.

## Try the demo

Start with the two example profiles. Move the slider and watch the winner.

| Weight on the lower prediction | Top pick | Viewer A | Viewer B | Group |
|---|---|---:|---:|---:|
| 0% | The Godfather | 4.396 | 4.017 | 4.207 |
| 70% | 12 Angry Men | 4.273 | 4.058 | 4.091 |
| 100% | Cool Hand Luke | 4.070 | 4.078 | 4.070 |

At 70%, 12 Angry Men beats The Godfather because B's predicted rating rises
enough to compensate for A's drop. For 12 Angry Men the calculation is
`0.30 × (4.273 + 4.058) / 2 + 0.70 × 4.058 ≈ 4.09`. The app uses unrounded
values. The opening weight illustrates a change in rank, with no claim that
70% is optimal.

Open either viewer's controls to replace movies and rate them from 0.5 to 5.
Try giving a favorite a low rating and check how the recommendations change.
Open **Why this pick?** to see how much evidence each prediction has.

## Read the code

**recommend.py** contains the model. Follow the functions in order.

1. `load_ratings` creates a table with one row per user and one column per
   movie. A missing value means the user gave no rating.
2. `build_model` keeps movies with at least 50 ratings to avoid relying on
   tiny samples. In the full dataset, 450 films qualify. Subtract each user's
   mean from their ratings, then replace missing entries with zero. A zero
   now means no preference signal. Divide each row by its Euclidean length
   so its direction describes the user's taste.
3. `predict` centers and normalizes the new viewer's ratings too. The dot
   product (`@`) with each normalized row gives cosine similarity. Only
   selected movies contribute to the dot product. The historical user's
   length includes all their rated movies in the filtered catalog.
4. Keep up to 30 users with the highest positive similarity. For each film,
   average their original ratings weighted by similarity. Only users who
   rated that film contribute. Give the community mean a weight of one
   to stabilize estimates. For example, two neighbors with weights 0.6
   and 0.4 who gave 5 and 3, with a community mean of 4, yield
   `(0.6 × 5 + 0.4 × 3 + 4) / (0.6 + 0.4 + 1) = 4.1`.
5. Adjust for generous or strict viewers. Sum the differences between their
   ratings and each film's community mean, then divide by the number of
   ratings plus five. The five extra zero differences keep a small profile
   from moving every prediction too far. Clip to the allowed rating range.
   Identical input scores give no direction after centering, so the model
   returns community averages directly.
6. `group_score` blends the average and the lower prediction. **app.py**
   removes films already rated by either person and shows the top five.

The 50-rating cutoff, 30 neighbors and five extra differences are design
choices. They trade coverage and personalization for more stable estimates.

## Does it work?

**evaluate.py** holds out 20% of users before filtering movies or building
the model. For each test user with at least 15 eligible ratings, it reveals
five random ratings and predicts the rest. Mean absolute error measures
how far predictions are from actual ratings in stars. Lower is better.

| Split | Community mean | Personalized |
|---|---:|---:|
| 42 (development) | 0.6206 | 0.6067 |
| 7 (second check) | 0.7049 | 0.6766 |

For each pair with at least ten hidden movies in common, each rule picks
one of those movies. The table shows how often **both** real ratings for
that pick were at least four stars.

| Ranking rule | Split 42 · 2,855 pairs | Split 7 · 2,044 pairs |
|---|---:|---:|
| Community mean | 72.29% | 65.12% |
| Average of predictions | 69.95% | 64.43% |
| Equal weight on average and lower prediction | 68.37% | 65.17% |
| Lower prediction alone | 66.80% | 64.33% |

Personalization reduced individual errors on both splits. That gain did
not translate into a consistent winner for pairs. On split 7 the balanced
rule beat the community mean by just one pair. Predicting a rating and
choosing the single best movie are different tasks.

These are simulated pairs. Users recur across pairs, the splits may overlap,
and the experiment only ranks movies both users chose to rate. It cannot
establish how real couples would respond to unseen recommendations.

## Data

[GroupLens MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/)
contains 100,836 ratings from 610 users. The included movies and ratings
files are distributed under the original conditions in [data/README.txt](data/README.txt).
The dataset dates to 2018 and excludes newer releases.

F. Maxwell Harper and Joseph A. Konstan. 2015. [The MovieLens Datasets:
History and Context](https://doi.org/10.1145/2827872). ACM TiiS 5(4).
