import streamlit as st
import pandas as pd
from series_recommender import recommend

st.title("🎬 Series Recommender System")
st.write("Find similar TV Series and Movies")

df = pd.read_csv("netflix_titles.csv")

series_name = st.text_input("Enter a Series or Movie Name:")

if st.button("Recommend"):
    if series_name:
        recommendations = recommend(series_name)
        st.subheader("Top Recommendations:")
        for i, rec in enumerate(recommendations, 1):
            st.write(f"{i}. {rec}")
    else:
        st.warning("Please enter a series/movie name.")
