# Movie Night for Two

Can two viewers find a movie they both like? This project uses **user-based
collaborative filtering** to predict two ratings, then experiments with how
to combine them. The model learns from rating patterns. Genre filters remove candidates after scoring.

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
| 0% | Schindler's List | 4.344 | 4.094 | 4.219 |
| 70% | The Shawshank Redemption | 4.135 | 4.137 | 4.135 |
| 100% | The Shawshank Redemption | 4.135 | 4.137 | 4.135 |

At 70%, The Shawshank Redemption wins by about 0.003 stars because its
lower prediction is higher. The app ranks using unrounded values.
The opening weight illustrates a change in rank, with no claim that
70% is optimal.

Use **Exclude genres** to hide films matching any selected genre. Compare
the two predicted ratings in the chart. **Reset demo** restores both
example profiles, clears exclusions and returns the slider to 70%.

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
4. Require at least three films in common. Keep up to 30 users with the highest positive similarity. For each film,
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
   returns community averages directly. Profiles with fewer than three
   films also use community averages.
6. `group_score` blends the average and the lower prediction. **app.py**
   removes films already rated by either person and shows the top five.

The 50-rating cutoff, 30 neighbors and five extra differences are design
choices. They trade coverage and personalization for more stable estimates.

## Does it work?

**evaluate.py** holds out 20% of users before filtering movies or building
the model. For each test user with at least 20 eligible ratings, it reserves
ten random ratings for the profile and scores predictions on the rest.
Shorter profiles use the first three or five of the ten. This keeps the
test ratings identical across experiments. Mean absolute error (MAE) is
measured in stars. Lower is better.

| Experiment | Split 42 | Split 7 |
|---|---:|---:|
| Community mean | 0.6175 | 0.7002 |
| **Demo (5 ratings, 30 neighbors, 3 shared)** | **0.5943** | **0.6654** |
| Require 1 shared film | 0.6036 | 0.6720 |
| Require 2 shared films | 0.5978 | 0.6686 |
| 10 neighbors | 0.5984 | 0.6684 |
| 20 neighbors | 0.5967 | 0.6661 |
| 50 neighbors | 0.5938 | 0.6642 |
| 3 profile ratings | 0.5985 | 0.6728 |
| 10 profile ratings | 0.5862 | 0.6581 |

Each row changes one demo setting. Requiring three shared films reduced
error on both splits. Increasing the neighbor limit from 30 to 50 saved
at most 0.0012 stars, so the demo keeps 30. Giving the model ten ratings
helped more. Both splits informed these choices.

For pairs with at least ten hidden movies in common, each rule picks
one of those movies using the five-rating demo configuration. The table
shows how often both actual ratings were at least four stars.

| Ranking rule | Split 42 · 2,343 pairs | Split 7 · 1,560 pairs |
|---|---:|---:|
| Community mean | 70.55% | 65.77% |
| Average of predictions | 69.78% | 66.67% |
| 50% weight on lower prediction | 69.87% | 67.63% |
| 70% weight on lower prediction | 69.65% | 68.27% |
| Lower prediction alone | 69.27% | 68.46% |

Personalization reduced individual errors on both splits. For pairs,
the community mean won on split 42 and the lower prediction won on split 7.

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
