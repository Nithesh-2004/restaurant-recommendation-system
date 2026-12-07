
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Restaurant Recommendation System",
    page_icon="🍽️",
    layout="wide"
)

model = joblib.load("best_restaurant_model.pkl")
features = joblib.load("model_features.pkl")
restaurants = pd.read_pickle("restaurant_data.pkl")

cost_column = "approx_cost(for two people)"

st.title("🍽️ Restaurant Recommendation System")
st.write(
    "Find restaurants based on your preferred location, "
    "cuisine, and budget."
)

locations = sorted(
    restaurants["location"].dropna().unique().tolist()
)

location = st.selectbox("Choose Location", locations)

cuisine_options = sorted(
    set(
        cuisine.strip()
        for cuisines in restaurants["cuisines"].dropna()
        for cuisine in cuisines.split(",")
    )
)

cuisine = st.selectbox("Choose Cuisine", cuisine_options)

budget = st.number_input(
    "Maximum cost for two people (₹)",
    min_value=0,
    value=500,
    step=100
)

top_n = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=20,
    value=10
)

if st.button("Recommend Restaurants"):
    result = restaurants[
        (restaurants["location"] == location)
        & (
            restaurants["cuisines"].str.contains(
                cuisine, case=False, na=False
            )
        )
        & (restaurants[cost_column] <= budget)
    ].copy()

    if result.empty:
        st.warning("No matching restaurants found.")
    else:
        result["predicted_rating"] = model.predict(
            result[features]
        )

        result = result.drop_duplicates(
            subset=["name", "location", "cuisines"]
        )

        result = result.sort_values(
            ["predicted_rating", "votes"],
            ascending=False
        ).head(top_n)

        st.subheader("Recommended Restaurants")

        st.dataframe(
            result[
                [
                    "name",
                    "location",
                    "cuisines",
                    cost_column,
                    "rate",
                    "predicted_rating",
                    "votes"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )
