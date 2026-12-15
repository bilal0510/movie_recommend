"""Interactive MovieLens demo. Run with streamlit run app.py."""

import pandas as pd
import streamlit as st

from download_data import DATA, DataError
from recommend import (
    build_model, genre_features, group_score, load_ratings, predict,
    ranking_scores,
)


@st.cache_data
def load_demo():
    model = build_model(load_ratings())
    catalog = pd.read_csv(DATA / "movies.csv", index_col="movieId")
    return model, catalog.loc[model[0].columns].sort_values("title")


DEFAULT_TEMPLATE = "Mixed tastes"
TEMPLATES = {
    DEFAULT_TEMPLATE: {
        "A": {79132: 5.0, 2571: 4.5, 1: 2.0, 4306: 2.5, 1214: 4.0},
        "B": {79132: 2.0, 2571: 2.5, 1: 5.0, 4306: 4.5, 1214: 3.0},
    },
    "Animation": {
        "A": {78499: 5.0, 1: 5.0},
        "B": {8360: 5.0},
    },
    "Sci-fi": {
        "A": {2571: 5.0, 260: 4.5, 1: 2.0},
        "B": {1210: 5.0, 1196: 4.0, 4306: 2.0},
    },
    "Romance": {
        "A": {1307: 5.0, 597: 4.5, 1214: 1.5},
        "B": {6942: 5.0, 2671: 4.5, 2571: 2.0},
    },
    "Horror": {
        "A": {1258: 5.0, 1407: 4.5},
        "B": {1219: 5.0, 1997: 4.5},
    },
}


def load_template():
    template = TEMPLATES[st.session_state["template"]]
    for viewer, example in template.items():
        st.session_state[viewer] = list(example)
        for movie, rating in example.items():
            st.session_state[f"{viewer}-{movie}"] = rating
    st.session_state["genres"] = []
    st.session_state["balance"] = 70


def reset_demo():
    st.session_state["template"] = DEFAULT_TEMPLATE
    load_template()


def get_profile(viewer, titles):
    with st.expander(f"Viewer {viewer} · Edit ratings"):
        selected = st.multiselect(
            "Movies", titles.index.tolist(),
            format_func=titles.get, key=viewer, max_selections=10
        )
        ratings = {}
        for movie in selected:
            key = f"{viewer}-{movie}"
            st.session_state.setdefault(key, 4.0)
            ratings[movie] = st.slider(titles[movie], 0.5, 5.0, step=0.5, key=key)
    return pd.Series(ratings, dtype=float)


st.set_page_config(page_title="Movie Night for Two", page_icon="🍿")
st.title("Movie Night for Two")
st.caption("New movies start at 4 stars. Give 3 for neutral, more for a like, or less for a dislike.")
try:
    model, catalog = load_demo()
except DataError as exc:
    st.error(str(exc))
    st.stop()

titles = catalog["title"]
templates, reset = st.columns([4, 1], vertical_alignment="bottom")
templates.radio("Demo template", list(TEMPLATES), horizontal=True, key="template",
                on_change=load_template)
reset.button("Reset demo", on_click=reset_demo)
if "A" not in st.session_state:
    load_template()
left, right = st.columns(2)
with left:
    a = get_profile("A", titles)
with right:
    b = get_profile("B", titles)

genres = catalog["genres"].str.split("|", regex=False)
with st.expander("Filters and scoring"):
    excluded = st.multiselect("Exclude genres", sorted(genres.explode().unique()), key="genres")
    weight = st.slider("Weight on the lower match score", 0, 100, step=10,
                       format="%d%%", key="balance")
    st.caption("0% averages both scores. At 100%, only the lower score counts.")

if a.empty or b.empty:
    st.info("Select a movie for each viewer to continue.")
    st.stop()
if a.eq(3).all() and b.eq(3).all():
    st.info("All ratings are neutral. Rate a movie above or below 3 stars for a personalized pick.")

first = predict(model, a)
second = predict(model, b)
averages = model[0].mean()
features = genre_features(catalog)
match_a = ranking_scores(first["rating"], averages, a, features)
match_b = ranking_scores(second["rating"], averages, b, features)
scores = group_score(match_a, match_b, weight / 100)
unseen = scores.drop(a.index.union(b.index))
if excluded:
    blocked = genres.apply(lambda labels: bool(set(excluded).intersection(labels)))
    unseen = unseen.drop(blocked[blocked].index, errors="ignore")
if unseen.empty:
    st.info("No unseen films match. Remove a genre exclusion or reset the demo.")
    st.stop()
top = unseen.nlargest(5)
best = top.index[0]

with st.container(border=True):
    st.caption("TOP PICK")
    st.subheader(titles[best])
    st.write(catalog.at[best, "genres"].replace("|", " · "))
    left, middle, right = st.columns(3)
    x = first.at[best, "rating"]
    y = second.at[best, "rating"]
    left.metric("Viewer A prediction", f"{x:.2f} / 5")
    middle.metric("Viewer B prediction", f"{y:.2f} / 5")
    right.metric("Group match", f"{top[best]:.2f} pts")
    with st.expander("Why this pick?"):
        for viewer, predictions in [("A", first), ("B", second)]:
            method = predictions.at[best, "method"]
            if method == "community":
                st.write(f"**Viewer {viewer}** uses the community average. Ratings above "
                         "or below 3 stars can help tailor picks.")
                continue
            if method == "movies":
                st.write(f"**Viewer {viewer}** · We compared the audience for this film "
                         "with the audiences for your rated movies.")
                continue
            count = predictions.at[best, "votes"]
            offset = predictions.at[best, "offset"]
            st.write(f"**Viewer {viewer}** · {count} similar users rated this film. "
                     f"The community average adds one vote before a "
                     f"{offset:+.2f}-star rating scale adjustment.")
        st.write("The match score starts with the predicted rating, gives less weight "
                 "to the community average, and adjusts for genres shared with films "
                 "each viewer liked or disliked.")
        st.write(f"Viewer A match {match_a[best]:.2f} · Viewer B match {match_b[best]:.2f}")

st.subheader("Top recommendations")
table = pd.DataFrame({
    "Movie": titles.loc[top.index],
    "Genres": catalog.loc[top.index, "genres"].str.replace("|", ", ", regex=False),
    "Viewer A": first.loc[top.index, "rating"],
    "Viewer B": second.loc[top.index, "rating"],
    "Group match (pts)": top,
})
st.dataframe(table.round(3), hide_index=True)
st.subheader("Predicted ratings by viewer")
st.bar_chart(table, x="Movie", y=["Viewer A", "Viewer B"], horizontal=True,
             stack=False, color=["#F6C882", "#76CBD5"])
st.caption(f"MovieLens Latest Small · {len(catalog)} films with at least 50 ratings · "
           "Movies rated by either viewer are excluded.")
