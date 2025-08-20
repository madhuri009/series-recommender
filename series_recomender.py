import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("netflix_titles.csv")

for col in ['cast', 'director', 'listed_in', 'description']:
    df[col] = df[col].fillna('')

df['combined_features'] = df['cast'] + " " + df['director'] + " " + df['listed_in'] + " " + df['description']

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined_features'])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

indices = pd.Series(df.index, index=df['title'].str.lower()).drop_duplicates()

def recommend(title, n=5):
    title = title.lower()
    if title not in indices:
        return ["Series not found! Please check the name."]
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top = sim_scores[1:n+1]
    recommended = [df['title'].iloc[i[0]] for i in top]
    return recommended
