"""
Project C (Recommender System): Movie Recommender

Content-based recommendation: each movie is turned into a TF-IDF vector from its
genres + plot description, and movies with the most similar vectors are
recommended (cosine similarity). You can also search by a free-text request,
like "space adventure with robots".

Comes with 30 built-in movies so it runs instantly. To make it bigger, give it
your own CSV with columns: title,genres,description
    python movie_recommender.py --csv my_movies.csv

Run:
    pip install scikit-learn pandas
    python movie_recommender.py                      # demo
    python movie_recommender.py --movie "Inception"  # similar movies
    python movie_recommender.py --query "funny animated family adventure"
"""
import argparse

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MOVIES = [
    ("Inception", "Sci-Fi Thriller", "A thief who steals secrets through dream sharing technology is given a task to plant an idea in a target's mind"),
    ("Interstellar", "Sci-Fi Drama", "Astronauts travel through a wormhole near Saturn to find a new home for humanity as Earth is dying"),
    ("The Matrix", "Sci-Fi Action", "A hacker discovers reality is a simulation controlled by machines and joins a rebellion to free humanity"),
    ("Blade Runner 2049", "Sci-Fi Mystery", "A young replicant blade runner uncovers a secret that could plunge society into chaos and hunts a missing legend"),
    ("Ex Machina", "Sci-Fi Thriller", "A programmer is invited to test whether a humanoid robot with artificial intelligence has real consciousness"),
    ("WALL-E", "Animation Family Sci-Fi", "A lonely waste cleaning robot on a deserted Earth falls in love and journeys into space to save humanity"),
    ("Toy Story", "Animation Family Comedy", "A cowboy doll feels threatened when a new spaceman toy arrives and they get lost together and must find their way home"),
    ("Finding Nemo", "Animation Family Adventure", "A worried clownfish crosses the ocean with a forgetful friend to rescue his lost son from a dentist's tank"),
    ("The Lion King", "Animation Family Drama", "A young lion prince flees his kingdom after his father's murder and must return to reclaim his throne"),
    ("Shrek", "Animation Comedy Fantasy", "A grumpy ogre rescues a princess with a talkative donkey to get his swamp back from a tiny lord"),
    ("The Dark Knight", "Action Crime Drama", "Batman faces the Joker, a criminal mastermind who wants to plunge Gotham City into anarchy"),
    ("Mad Max Fury Road", "Action Adventure Sci-Fi", "In a desert wasteland a woman rebels against a tyrant and escapes with the help of a drifter in a high speed chase"),
    ("John Wick", "Action Thriller", "A retired hitman comes back to take revenge on gangsters who killed his dog and stole his car"),
    ("Mission Impossible Fallout", "Action Thriller", "An agent races against time to stop a nuclear disaster with dangerous stunts and chases across the world"),
    ("The Godfather", "Crime Drama", "The aging head of a powerful crime family hands control of his empire to his reluctant son"),
    ("Goodfellas", "Crime Drama Biography", "The story of a young man rising through the ranks of the mob over three decades of crime and betrayal"),
    ("Pulp Fiction", "Crime Drama", "Hitmen, a boxer and a gangster's wife weave through intertwined stories of violence and redemption in Los Angeles"),
    ("The Shawshank Redemption", "Drama", "Two imprisoned men bond over many years finding solace and eventual redemption through acts of decency"),
    ("Forrest Gump", "Drama Romance", "A kind man with a low IQ unwittingly takes part in major historical events while pining for his childhood love"),
    ("The Notebook", "Romance Drama", "A poor young man and a rich young woman fall deeply in love in the 1940s and are separated by their families"),
    ("La La Land", "Romance Musical Drama", "A jazz pianist and an aspiring actress fall in love while chasing their dreams in Los Angeles"),
    ("Titanic", "Romance Drama", "A young aristocrat falls in love with a poor artist aboard the ill fated ship that hits an iceberg"),
    ("The Conjuring", "Horror Mystery", "Paranormal investigators help a family terrorized by a dark presence in their remote farmhouse"),
    ("Get Out", "Horror Mystery Thriller", "A young black man visits his white girlfriend's family estate and discovers a disturbing secret"),
    ("A Quiet Place", "Horror Sci-Fi", "A family must live in silence to hide from creatures that hunt by sound"),
    ("Superbad", "Comedy", "Two high school friends try to buy alcohol for a party before graduating and getting separated for college"),
    ("The Hangover", "Comedy", "Three friends wake up after a bachelor party in Las Vegas with no memory and must find the missing groom"),
    ("Harry Potter and the Sorcerer's Stone", "Fantasy Adventure Family", "An orphan discovers he is a wizard and begins his first year at a magical school full of secrets"),
    ("The Lord of the Rings", "Fantasy Adventure", "A young hobbit and a fellowship set out to destroy a powerful ring and defeat the dark lord of Mordor"),
    ("Avengers Endgame", "Action Sci-Fi Adventure", "Surviving heroes assemble once more to reverse the destruction caused by a mad titan and restore the universe"),
]


# Everyday words people type -> words that appear in our movie data.
SYNONYMS = {
    "scary": "horror", "ghost": "horror paranormal", "ghosts": "horror paranormal",
    "haunted": "horror paranormal", "creepy": "horror", "romantic": "romance love",
    "funny": "comedy", "hilarious": "comedy", "cartoon": "animation", "kids": "family animation",
    "space": "sci-fi astronauts", "robots": "robot sci-fi", "robot": "sci-fi robot",
    "fight": "action", "gangster": "crime mob", "mafia": "crime mob", "music": "musical",
    "magic": "fantasy wizard", "wizard": "fantasy", "sad": "drama", "heist": "crime thief",
}
GENERIC_WORDS = {"movie", "movies", "film", "films", "story", "stories", "something", "want", "watch", "like"}


def expand_query(query):
    words = [w for w in query.lower().split() if w not in GENERIC_WORDS]
    extra = [SYNONYMS[w] for w in words if w in SYNONYMS]
    return " ".join(words + extra)


class MovieRecommender:
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        text = (self.df["genres"] + " ") * 2 + self.df["description"]  # genres count double
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(text)

    def similar_to(self, title, n=5):
        matches = self.df[self.df["title"].str.lower() == title.lower()]
        if matches.empty:
            close = self.df[self.df["title"].str.lower().str.contains(title.lower())]["title"].tolist()
            raise ValueError(f"'{title}' not found. Did you mean: {close or self.df['title'].head(5).tolist()}")
        idx = matches.index[0]
        scores = cosine_similarity(self.matrix[idx], self.matrix)[0]
        scores[idx] = -1  # do not recommend the same movie
        best = scores.argsort()[::-1][:n]
        return [(self.df.loc[i, "title"], self.df.loc[i, "genres"], scores[i]) for i in best]

    def search(self, query, n=5):
        scores = cosine_similarity(self.vectorizer.transform([expand_query(query)]), self.matrix)[0]
        best = scores.argsort()[::-1][:n]
        return [(self.df.loc[i, "title"], self.df.loc[i, "genres"], scores[i]) for i in best if scores[i] > 0]


def show(title, results):
    print(f"\n{title}")
    if not results:
        print("  No matches found.")
    for i, (name, genres, score) in enumerate(results, 1):
        print(f"  {i}. {name}  [{genres}]  match {score:.0%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--movie", help="recommend movies similar to this title")
    p.add_argument("--query", help="describe what you want to watch")
    p.add_argument("--csv", help="your own CSV with columns title,genres,description")
    p.add_argument("-n", type=int, default=5)
    a = p.parse_args()

    df = pd.read_csv(a.csv) if a.csv else pd.DataFrame(MOVIES, columns=["title", "genres", "description"])
    rec = MovieRecommender(df)
    print(f"Loaded {len(df)} movies.")

    if a.movie:
        try:
            show(f"Because you liked '{a.movie}':", rec.similar_to(a.movie, a.n))
        except ValueError as e:
            print(f"\n{e}")
    elif a.query:
        show(f"Results for '{a.query}':", rec.search(a.query, a.n))
    else:  # demo
        show("Because you liked 'Inception':", rec.similar_to("Inception", a.n))
        show("Because you liked 'Toy Story':", rec.similar_to("Toy Story", a.n))
        show("Search: 'romantic love story with music':", rec.search("romantic love story with music", a.n))
        show("Search: 'scary movie with ghosts':", rec.search("scary movie with ghosts", a.n))


if __name__ == "__main__":
    main()
