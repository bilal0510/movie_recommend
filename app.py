"""Interactive MovieLens demo. Run with streamlit run app.py."""

import pandas as pd
import streamlit as st

from recommend import DATA, build_model, group_score, load_ratings, predict


@st.cache_data
def load_demo():
    model = build_model(load_ratings())
    catalog = pd.read_csv(DATA / "movies.csv", index_col="movieId")
    return model, catalog.loc[model[0].columns].sort_values("title")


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
left, right = st.columns(2)
with left:
    a = get_profile("A", titles, {79132: 5.0, 2571: 4.5, 1: 2.0, 4306: 2.5, 1214: 4.0})
with right:
    b = get_profile("B", titles, {79132: 2.0, 2571: 2.5, 1: 5.0, 4306: 4.5, 1214: 3.0})

if a.empty or b.empty:
    st.info("Select a movie for each viewer to continue.")
    st.stop()
if a.nunique() == 1 or b.nunique() == 1:
    st.info("A viewer with no variation in ratings gets community averages. Try two different scores.")

weight = st.slider("Weight on the lower prediction", 0, 100, 70, 10, format="%d%%")
st.caption("0% ranks by the average. At 100%, only the lower prediction counts.")

first = predict(model, a)
second = predict(model, b)
scores = group_score(first["rating"], second["rating"], weight / 100)
unseen = scores.drop(a.index.union(b.index))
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
        st.write("For each viewer we find up to 30 MovieLens users with similar rating patterns.")
        for viewer, predictions in [("A", first), ("B", second)]:
            count = predictions.at[best, "votes"]
            offset = predictions.at[best, "offset"]
            st.write(f"**Viewer {viewer}** · {count} similar users rated this film. "
                     f"Rating scale adjustment {offset:+.2f} stars.")
        st.write(f"The community average of {model[0][best].mean():.2f} adds one vote "
                 "before the adjustment. With no neighbor votes, it is the starting score.")
        st.write(f"Group score = {100-weight}% × {(x+y)/2:.3f} (average) "
                 f"+ {weight}% × {min(x,y):.3f} (lower prediction)")

st.subheader("Top five")
table = pd.DataFrame({
    "Movie": titles.loc[top.index],
    "Viewer A": first.loc[top.index, "rating"],
    "Viewer B": second.loc[top.index, "rating"],
    "Group": top,
})
st.dataframe(table.round(3), hide_index=True)
st.caption(f"MovieLens Latest Small · {len(catalog)} films with at least 50 ratings · "
           "Movies rated by either viewer are excluded.")
