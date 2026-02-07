import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
from PIL import Image
from io import BytesIO

st.set_page_config(page_title="Movie Recommendation Engine", layout="wide")
st.title("🎬 Movie Recommendation Engine")
st.write("Select a movie and get top recommendations with posters and ratings!")

# --- Integrated Movie Dataset ---
data = [
    ["Inception","Action,Sci-Fi","A thief steals secrets using dream-sharing technology.","https://image.tmdb.org/t/p/w500/qmDpIHrmpJINaRKAfWQfftjCdyi.jpg",8.8],
    ["Interstellar","Adventure,Sci-Fi","Explorers travel through a wormhole to save humanity.","https://image.tmdb.org/t/p/w500/rAiYTfKGqDCRIIqo664sY9XZIvQ.jpg",8.6],
    ["The Dark Knight","Action,Drama","Batman faces the Joker, a criminal mastermind.","https://image.tmdb.org/t/p/w500/qJ2tW6WMUDux911r6m7haRef0WH.jpg",9.0],
    ["Forrest Gump","Drama,Romance","Life story of Forrest Gump across decades.","https://image.tmdb.org/t/p/w500/saHP97rTPS5eLmrLQEcANmKrsFl.jpg",8.8],
    ["Titanic","Romance,Drama","A love story aboard the ill-fated Titanic ship.","https://image.tmdb.org/t/p/w500/kHXEpyfl6zqn8a6YuozZUujufXf.jpg",7.8],
    ["The Matrix","Action,Sci-Fi","A hacker discovers reality is a computer simulation.","https://image.tmdb.org/t/p/w500/aOY0lD2rh2S6uqMNoI6i6Vg5Rjk.jpg",8.7],
    ["The Lion King","Animation,Adventure","A young lion prince flees his kingdom after his father’s death.","https://image.tmdb.org/t/p/w500/2bXbqYdUdNVa8VIWXVfclP2ICtT.jpg",8.5],
    ["Avengers: Endgame","Action,Adventure","Superheroes unite to undo Thanos’s destruction.","https://image.tmdb.org/t/p/w500/or06FN3Dka5tukK1e9sl16pB3iy.jpg",8.4],
    ["Gladiator","Action,Drama","A Roman general seeks vengeance against a corrupt emperor.","https://image.tmdb.org/t/p/w500/ty8TGRuvJLPUmAR1H1nRIsgwvim.jpg",8.5],
    ["The Shawshank Redemption","Drama","Two prisoners bond and find redemption.","https://image.tmdb.org/t/p/w500/q6y0Go1tsGEsmtFryDOJo3dEmqu.jpg",9.3],
    ["The Godfather","Crime,Drama","The aging patriarch of a crime family transfers control to his son.","https://image.tmdb.org/t/p/w500/eEslKSwcqmiNS6va24Pbxf2UKmJ.jpg",9.2],
    ["Pulp Fiction","Crime,Drama","The lives of criminals intertwine in a series of incidents.","https://image.tmdb.org/t/p/w500/dM2w364MScsjFf8pfMbaWUcWrR.jpg",8.9],
    ["The Avengers","Action,Adventure","Superheroes assemble to save the world from Loki.","https://image.tmdb.org/t/p/w500/RYMX2wcKCBAr24UyPD7xwmjaTn.jpg",8.0],
    ["Joker","Crime,Drama","A mentally troubled comedian descends into insanity.","https://image.tmdb.org/t/p/w500/udDclJoHjfjb8Ekgsd4FDteOkCU.jpg",8.5],
    ["Parasite","Thriller,Drama","A poor family schemes to infiltrate a wealthy household.","https://image.tmdb.org/t/p/w500/7IiTTgloJzvGI1TAYymCfbfl3vT.jpg",8.6],
    ["Spider-Man: No Way Home","Action,Adventure","Spider-Man faces multiverse villains threatening the world.","https://image.tmdb.org/t/p/w500/1g0dhYtq4irTY1GPXvft6k4YLjm.jpg",8.7],
    ["Black Panther","Action,Adventure","A king rises to protect his nation and the world.","https://image.tmdb.org/t/p/w500/lFSSLTlFozwpaGlO31OoUeirBgQ.jpg",7.3],
    ["Toy Story","Animation,Adventure","Toys come to life and embark on adventures.","https://image.tmdb.org/t/p/w500/uXDfjJbdP4ijW5hWSBrPrlKpxab.jpg",8.3],
    ["Up","Animation,Adventure","An elderly man flies his house to South America.","https://image.tmdb.org/t/p/w500/9mmZwe5RV2hc7C8f0AJSPPWHuF7.jpg",8.2],
    ["Coco","Animation,Adventure","A young boy explores the Land of the Dead to learn about family.","https://image.tmdb.org/t/p/w500/eKi8dIrr8voobbaGzDpe8w0PVbC.jpg",8.4],
    ["Deadpool","Action,Comedy","A mercenary gains superpowers and seeks revenge.","https://image.tmdb.org/t/p/w500/inVq3FRqcYIRl2la8iZikYYxFNR.jpg",8.0],
    ["La La Land","Romance,Drama","A jazz musician and actress fall in love in Los Angeles.","https://image.tmdb.org/t/p/w500/uDO8zWDhfWwoFdKS4fzkUJt0Rf0.jpg",8.0],
    ["The Notebook","Romance,Drama","A love story spanning decades, tested by time and memory.","https://image.tmdb.org/t/p/w500/rDs7xKsd3YqVgZz6Mqqjh5JfUjM.jpg",7.9],
    ["Avatar","Action,Adventure","Humans explore Pandora and clash with the indigenous Na’vi.","https://image.tmdb.org/t/p/w500/kmcqlZGaSh20zpTbuoF0Cdn07dT.jpg",7.8],
    ["Doctor Strange","Action,Fantasy","A surgeon learns magic to protect reality from mystical threats.","https://image.tmdb.org/t/p/w500/wgQ7APnFpf1TuviKHXeEe3KnsTV.jpg",7.5],
    ["Guardians of the Galaxy","Action,Adventure","A group of misfits unite to save the galaxy.","https://image.tmdb.org/t/p/w500/y31QB9kn3XSudA15tV7UWQ9XLuW.jpg",8.0],
    ["Thor: Ragnarok","Action,Adventure","Thor must stop Hela from destroying Asgard.","https://image.tmdb.org/t/p/w500/sfb5z8K4HW7XJMDokDAv4K1aTAE.jpg",7.9],
    ["Iron Man","Action,Adventure","Tony Stark builds an armored suit to fight evil.","https://image.tmdb.org/t/p/w500/78lPtwv72eTNqFW9COBYI0dWDJa.jpg",7.9],
    ["Captain America: Civil War","Action,Adventure","Superheroes clash over government control.","https://image.tmdb.org/t/p/w500/qJQwJ2BCVbiRkKy35wPfxjV6I4r.jpg",7.8],
    ["Batman Begins","Action,Adventure","Bruce Wayne becomes Batman to fight crime in Gotham.","https://image.tmdb.org/t/p/w500/1P3ZyEq02wcTMd3iE4ebtLvncvH.jpg",8.2],
    ["Man of Steel","Action,Adventure","Superman learns to embrace his powers and save the world.","https://image.tmdb.org/t/p/w500/3YbZbT0hRbjH9on2R3cq4TEnmFQ.jpg",7.0],
    ["Wonder Woman","Action,Adventure","Diana, an Amazonian princess, fights in World War I.","https://image.tmdb.org/t/p/w500/7W2G6n5sxLPYfut9NwGZDRl3u3E.jpg",7.4],
    ["Justice League","Action,Adventure","Heroes unite to save the Earth from an alien threat.","https://image.tmdb.org/t/p/w500/lmXJ6AALyHkD5zj1lzZrTqXQLsn.jpg",6.9],
    ["Aquaman","Action,Adventure","Arthur Curry embraces his destiny as king of Atlantis.","https://image.tmdb.org/t/p/w500/5Kg76ldv7VxeX9YlcQXiowHgdX6.jpg",7.1],
    ["Suicide Squad","Action,Adventure","Antiheroes are recruited for a dangerous mission.","https://image.tmdb.org/t/p/w500/1hRoyzDtpgMU7Dz4JF22RANzQO7.jpg",6.0],
    ["Minions","Animation,Comedy","Yellow creatures cause chaos around the world.","https://image.tmdb.org/t/p/w500/q0R4crx2SehcEEQEkYObktdeFy.jpg",6.4],
    ["Despicable Me","Animation,Comedy","A villain adopts three girls and discovers love.","https://image.tmdb.org/t/p/w500/6Zf43lUmx8kNKJg9j7yMyTG2HcS.jpg",7.6],
    ["Shrek","Animation,Adventure","An ogre rescues a princess and finds friendship.","https://image.tmdb.org/t/p/w500/jHQxkP6XwH1WZX3wrLPv2VDBi7L.jpg",7.8],
    ["Finding Nemo","Animation,Adventure","A clownfish searches for his lost son in the ocean.","https://image.tmdb.org/t/p/w500/wZtPxuZ7uTyy1XvMMZtg8jW2OKU.jpg",8.1],
    ["Jumanji: Welcome to the Jungle","Action,Adventure","Teenagers are trapped inside a video game jungle.","https://image.tmdb.org/t/p/w500/3e2t5Y8hDzU0t5IypVUG2drZ03k.jpg",6.9],
    ["Jurassic Park","Adventure,Sci-Fi","Dinosaurs are cloned and chaos ensues in a theme park.","https://image.tmdb.org/t/p/w500/9i3plLl89DHMz7mahksDaAo7HIS.jpg",8.1],
    ["Jurassic World","Adventure,Sci-Fi","New dinosaurs escape and threaten humanity.","https://image.tmdb.org/t/p/w500/rhrkK3D8i80u4ktXv7ZqQv4Vfpa.jpg",7.0],
    ["Star Wars: A New Hope","Action,Adventure","A young hero fights to save the galaxy from the Empire.","https://image.tmdb.org/t/p/w500/6FfCtAuVAW8XJjZ7eWeLibRLWTw.jpg",8.6],
    ["Star Wars: The Empire Strikes Back","Action,Adventure","Rebels continue fighting the Empire in space battles.","https://image.tmdb.org/t/p/w500/7BuH8itoSrLExs2YZSsM01Qk2no.jpg",8.7],
    ["Star Wars: The Force Awakens","Action,Adventure","New heroes rise to fight an old evil force.","https://image.tmdb.org/t/p/w500/wqnLdwVXoBjKibFRR5U3y0aDUhs.jpg",7.9],
    ["Harry Potter and the Sorcerer's Stone","Fantasy,Adventure","A young boy discovers he is a wizard and attends Hogwarts.","https://image.tmdb.org/t/p/w500/5jkV5e7nJk9KMpN6QOd1SPQhM0o.jpg",7.6],
    ["Deadpool 2","Action,Comedy","Deadpool recruits a team to save a mutant boy.","https://image.tmdb.org/t/p/w500/3P52oz9HPQWxcwHOwxtyrVV1LKi.jpg",7.7],
    ["Doctor Strange 2","Action,Fantasy","Doctor Strange explores the multiverse to fix reality.","https://image.tmdb.org/t/p/w500/9Gtg2DzBhmYamXBS1hKAhiwbBKS.jpg",7.2],
    ["Black Widow","Action,Adventure","Natasha Romanoff confronts her dark past.","https://image.tmdb.org/t/p/w500/qAZ0pzat24kLdO3o8ejmbLxyOac.jpg",6.8],
    ["Shang-Chi","Action,Adventure","A martial artist faces his father and criminal empire.","https://image.tmdb.org/t/p/w500/1BIoJGKbXjdFDAqUEiA2VHqkK1Z.jpg",7.5],
    ["Eternals","Action,Adventure","Immortal beings defend Earth from ancient threats.","https://image.tmdb.org/t/p/w500/lcq8dVxeeOqHvvgcte707K0KVx5.jpg",6.7]
]

# Create DataFrame
df = pd.DataFrame(data, columns=["Title","Genre","Description","Poster_URL","Rating"])
df['Combined'] = df['Genre'] + " " + df['Description']

# TF-IDF and Cosine Similarity
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Combined'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Streamlit UI
movie_list = df['Title'].tolist()
selected_movie = st.selectbox("Select a movie you like:", movie_list)
top_n = st.slider("Number of recommendations:", 1, 10, 5)

# Recommendation Function
def recommend(movie_title, top_n=5):
    idx = df[df['Title'] == movie_title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    return df.iloc[movie_indices]

# Display Recommendations
if st.button("Show Recommendations"):
    recommendations = recommend(selected_movie, top_n)
    for i, row in recommendations.iterrows():
        st.subheader(f"{row['Title']} ({row['Rating']}/10)")
        st.write(f"**Genre:** {row['Genre']}")
        st.write(f"**Description:** {row['Description']}")
        # Load poster image via requests
        try:
            response = requests.get(row['Poster_URL'])
            img = Image.open(BytesIO(response.content))
            st.image(img, width=200)
        except:
            st.write("Poster not available")
        st.markdown("---")
