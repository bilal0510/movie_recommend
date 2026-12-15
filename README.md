# Movie Night for Two

Can two viewers find a movie they both like? This project uses **user-based
collaborative filtering** to predict two ratings, then experiments with how
to combine them. The model learns from rating patterns. The app adjusts
the ranking for each viewer's genre preferences and applies genre exclusions
after scoring.

## Run

From the project directory with Python 3.12 or later, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run `python evaluate.py` separately to reproduce the experiment. The first
run of either command downloads [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/)
from GroupLens (about 1 MB). The app and evaluation share the local
`data/` folder and work offline after that.

To prepare for an offline demo, run `python download_data.py` while online.
The downloader checks the ZIP's SHA-256 hash and saves only `movies.csv`,
`ratings.csv` and the original `README.txt`. Git ignores this folder.

## Try the demo

Choose **Mixed tastes**, **Animation**, **Sci-fi**, **Romance**, or **Horror**
under **Demo template**. Switching templates loads both viewers' movies
and ratings, clears genre exclusions and sets the balance to 70%.
You can edit either viewer's ratings after loading a template.

Open **Filters and scoring** to adjust
the balance. At 0% the app averages the two match scores. At 70% it gives
more weight to the lower score for each movie.
The app ranks using unrounded match scores and displays the predicted
ratings separately.

Use **Exclude genres** to hide films matching any selected genre. Compare
the two predicted ratings in the chart. **Reset demo** restores **Mixed tastes**.

Open either viewer's controls to replace movies and rate them from 0.5 to 5.
New selections start at 4 stars. A single rating above or below 3 stars
can influence the recommendations.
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
   When a viewer has too few ratings, identical scores, or no eligible
   neighbors, the model adjusts community averages using shared audience
   likes. A like is a MovieLens rating of at least four stars. The adjustment
   uses the correlation between the two films' likes to account for how
   popular each is. The viewer's ratings above three stars raise scores
   for positively correlated films, and ratings below three lower them.
6. `ranking_scores` reduces the influence of a film's community average
   and adjusts for genre overlap with films each viewer rated above or
   below three stars. With only one or two films, each viewer's genre
   weights sum to one in absolute value. With more films, the adjustment
   reflects the average strength of their opinions. `group_score` blends the average and lower match
   score. **app.py** removes films already rated by either person and shows
   the top five.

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
| **Demo (5 ratings, 30 neighbors, 3 shared)** | **0.5935** | **0.6654** |
| Require 1 shared film | 0.6029 | 0.6720 |
| Require 2 shared films | 0.5970 | 0.6686 |
| 10 neighbors | 0.5977 | 0.6684 |
| 20 neighbors | 0.5959 | 0.6661 |
| 50 neighbors | 0.5930 | 0.6642 |
| 3 profile ratings | 0.5958 | 0.6726 |
| 10 profile ratings | 0.5862 | 0.6581 |

Each row changes one demo setting. Requiring three shared films reduced
error on both splits. Increasing the neighbor limit from 30 to 50 saved
at most 0.0012 stars, so the demo keeps 30. Giving the model ten ratings
helped more. Both splits informed these choices.

For pairs with at least ten hidden movies in common, each rule picks
one of those movies using five ratings per viewer. The last row uses the
app's genre adjustment. The table shows how often both actual ratings
were at least four stars.

| Ranking rule | Split 42 · 2,343 pairs | Split 7 · 1,560 pairs |
|---|---:|---:|
| Community mean | 70.55% | 65.77% |
| Average of predictions | 69.83% | 66.67% |
| 50% weight on lower prediction | 70.17% | 67.63% |
| 70% weight on lower prediction | 69.91% | 68.27% |
| Lower prediction alone | 69.44% | 68.46% |
| App match at 70% | 68.16% | 64.17% |

Personalization reduced individual errors on both splits. For pairs,
the community mean won on split 42 and the lower prediction won on split 7.
On both splits, ranking by community mean alone picked more shared
favorites than the app's genre-adjusted ranking.

These are simulated pairs. Users recur across pairs, the splits may overlap,
and the experiment only ranks movies both users chose to rate. It cannot
establish how real couples would respond to unseen recommendations.

## Data

[GroupLens MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/)
contains 100,836 ratings from 610 users. The demo uses the September 2018
release and excludes newer movies. See the [GroupLens terms of use](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)
or the downloaded `data/README.txt`.

F. Maxwell Harper and Joseph A. Konstan. 2015. [The MovieLens Datasets:
History and Context](https://doi.org/10.1145/2827872). ACM TiiS 5(4).
