import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Données fictives ---
data = [
    {"titre": "Stranger Things", "genres": "science-fiction horreur mystère", "note": 8.7},
    {"titre": "Dark", "genres": "science-fiction mystère drame", "note": 8.8},
    {"titre": "La Casa de Papel", "genres": "action crime drame", "note": 8.3},
    {"titre": "The Witcher", "genres": "fantasy action aventure", "note": 8.2},
    {"titre": "Breaking Bad", "genres": "crime drame thriller", "note": 9.5},
    {"titre": "Narcos", "genres": "crime drame biographie", "note": 8.8},
    {"titre": "The Crown", "genres": "drame histoire biographie", "note": 8.7},
    {"titre": "Black Mirror", "genres": "science-fiction drame thriller", "note": 8.8},
    {"titre": "Umbrella Academy", "genres": "super-héros action comédie", "note": 8.0},
    {"titre": "Mindhunter", "genres": "crime drame thriller", "note": 8.6}
]

df = pd.DataFrame(data)

# --- Vectorisation des genres ---
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["genres"])
similarity_matrix = cosine_similarity(tfidf_matrix)

# --- Interface Streamlit ---
st.set_page_config(page_title="Netflix Reco", page_icon="🎬", layout="centered")

st.title("🎬 Recommandateur de Séries Netflix")
st.write("Choisis une série que tu aimes, et je t'en propose d'autres dans le même style.")

choix = st.selectbox("📺 Série que tu aimes :", df["titre"])

if choix:
    idx = df[df["titre"] == choix].index[0]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    
    st.subheader(f"Séries similaires à **{choix}** :")
    for i, score in scores[1:6]:  # les 5 plus proches
        st.write(f"- {df.iloc[i]['titre']} ({df.iloc[i]['note']}/10)")