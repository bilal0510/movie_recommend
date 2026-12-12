"""Interactive MovieLens demo. Run with streamlit run app.py."""

import pandas as pd
import streamlit as st

from recommend import DATA, build_model, group_score, load_ratings, predict


@st.cache_data
def load_demo():
    model = build_model(load_ratings())
    catalog = pd.read_csv(DATA / "movies.csv", index_col="movieId")
    return model, catalog.loc[model[0].columns].sort_values("title")


EXAMPLE_A = {79132: 5.0, 2571: 4.5, 1: 2.0, 4306: 2.5, 1214: 4.0}

EXAMPLE_B = {79132: 2.0, 2571: 2.5, 1: 5.0, 4306: 4.5, 1214: 3.0}

def reset_demo():
    for viewer, example in [("A", EXAMPLE_A), ("B", EXAMPLE_B)]:
        st.session_state[viewer] = list(example)
        for movie, rating in example.items():
            st.session_state[f"{viewer}-{movie}"] = rating
    st.session_state["genres"] = []
    st.session_state["balance"] = 70


def get_profile(viewer, titles, example):
    with st.expander(f"Viewer {viewer} · Edit ratings"):
        selected = st.multiselect(
            "Movies", titles.index.tolist(), default=list(example),
            format_func=titles.get, key=viewer, max_selections=10
        )
        ratings = {}
        for movie in selected:
            ratings[movie] = st.slider(
                titles[movie], 0.5, 5.0, example.get(movie, 3.0), 0.5,
                key=f"{viewer}-{movie}"
            )
    return pd.Series(ratings, dtype=float)


st.set_page_config(page_title="Movie Night for Two", page_icon="🍿")
st.title("Movie Night for Two")
st.write("Rate movies separately, then find a pick that works for both of you.")
model, catalog = load_demo()
titles = catalog["title"]
st.button("Reset demo", on_click=reset_demo)
st.caption("Rate at least three films with different scores for personalized picks.")
left, right = st.columns(2)
with left:
    a = get_profile("A", titles, EXAMPLE_A)
with right:
    b = get_profile("B", titles, EXAMPLE_B)

if a.empty or b.empty:
    st.info("Select a movie for each viewer to continue.")
    st.stop()
for viewer, profile in [("A", a), ("B", b)]:
    if len(profile) < 3 or profile.nunique() == 1:
        st.info(f"Viewer {viewer} uses community averages. Rate at least three films "
                "and use at least two different scores.")

genres = catalog["genres"].str.split("|", regex=False)
excluded = st.multiselect("Exclude genres", sorted(genres.explode().unique()), key="genres")

weight = st.slider("Weight on the lower prediction", 0, 100, 70, 10, format="%d%%", key="balance")
st.caption("0% ranks by the average. At 100%, only the lower prediction counts.")

first = predict(model, a)
second = predict(model, b)
scores = group_score(first["rating"], second["rating"], weight / 100)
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
    left.metric("Viewer A", f"{x:.2f} / 5")
    middle.metric("Viewer B", f"{y:.2f} / 5")
    right.metric("Group score", f"{top[best]:.2f} / 5")
    with st.expander("Why this pick?"):
        st.write("For each viewer we find up to 30 MovieLens users with similar rating patterns and at least three films in common.")
        for viewer, predictions in [("A", first), ("B", second)]:
            count = predictions.at[best, "votes"]
            offset = predictions.at[best, "offset"]
            st.write(f"**Viewer {viewer}** · {count} similar users rated this film. "
                     f"Rating scale adjustment {offset:+.2f} stars.")
        st.write(f"The community average of {model[0][best].mean():.2f} adds one vote "
                 "before the adjustment. With no neighbor votes, it is the starting score.")
        st.write(f"Group score = {100-weight}% × {(x+y)/2:.3f} (average) "
                 f"+ {weight}% × {min(x,y):.3f} (lower prediction)")

st.subheader("Top recommendations")
table = pd.DataFrame({
    "Movie": titles.loc[top.index],
    "Genres": catalog.loc[top.index, "genres"].str.replace("|", ", ", regex=False),
    "Viewer A": first.loc[top.index, "rating"],
    "Viewer B": second.loc[top.index, "rating"],
    "Group": top,
})
st.dataframe(table.round(3), hide_index=True)
st.subheader("Predicted ratings by viewer")
st.bar_chart(table, x="Movie", y=["Viewer A", "Viewer B"], horizontal=True,
             stack=False, color=["#F6C882", "#76CBD5"])
st.caption(f"MovieLens Latest Small · {len(catalog)} films with at least 50 ratings · "
           "Movies rated by either viewer are excluded.")
