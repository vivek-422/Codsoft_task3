# movie_recommender.py
import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import accuracy
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

# ================= CONFIG =================
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k/u.data"
MOVIE_URL = "https://files.grouplens.org/datasets/movielens/ml-100k/u.item"
TOP_N = 10
# ==========================================

# Load and preprocess data
def load_data():
    # Download data if not exists
    if not os.path.exists("u.data"):
        print("Downloading MovieLens 100K dataset...")
        import urllib.request
        urllib.request.urlretrieve(DATA_URL, "u.data")
        urllib.request.urlretrieve(MOVIE_URL, "u.item")
    
    # Load ratings
    columns = ['user_id', 'movie_id', 'rating', 'timestamp']
    ratings = pd.read_csv('u.data', sep='\t', names=columns, encoding='latin-1')
    
    # Load movie titles
    movie_cols = ['movie_id', 'title'] + [f'genre_{i}' for i in range(19)]
    movies = pd.read_csv('u.item', sep='|', names=movie_cols, encoding='latin-1', usecols=[0, 1])
    movie_dict = dict(zip(movies.movie_id, movies.title))
    
    return ratings, movie_dict

ratings, movie_dict = load_data()
print(f"Loaded {len(ratings)} ratings for {ratings.movie_id.nunique()} movies.")

# Build Surprise dataset
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['user_id', 'movie_id', 'rating']], reader)
trainset, testset = train_test_split(data, test_size=0.2)

# Train SVD model
print("Training SVD model...")
svd = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
svd.fit(trainset)

# Evaluate
predictions = svd.test(testset)
rmse = accuracy.rmse(predictions, verbose=False)
print(f"RMSE: {rmse:.4f}")

# Save model
with open('svd_recommender.pkl', 'wb') as f:
    pickle.dump(svd, f)
with open('movie_dict.pkl', 'wb') as f:
    pickle.dump(movie_dict, f)

print("Model and data saved.")

# ================= RECOMMEND MOVIES =================
def recommend_movies(user_id, n=TOP_N):
    """Recommend top N movies for a user"""
    # Get all movie IDs
    all_movie_ids = list(movie_dict.keys())
    
    # Predict ratings for all movies
    predictions = []
    for movie_id in all_movie_ids:
        pred = svd.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))
    
    # Sort by predicted rating
    predictions.sort(key=lambda x: x[1], reverse=True)
    
    # Get movies already rated by user
    rated_movies = ratings[ratings['user_id'] == user_id]['movie_id'].tolist()
    
    # Recommend unrated movies
    recommendations = []
    for movie_id, rating in predictions:
        if movie_id not in rated_movies and len(recommendations) < n:
            title = movie_dict.get(movie_id, "Unknown")
            recommendations.append((title, round(rating, 2)))
    
    return recommendations

# ================= VISUALIZATION =================
def plot_user_ratings(user_id, top_n=10):
    user_ratings = ratings[ratings['user_id'] == user_id]
    user_ratings = user_ratings.merge(pd.DataFrame(list(movie_dict.items()), columns=['movie_id', 'title']), on='movie_id')
    user_ratings = user_ratings.sort_values('rating', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='rating', y='title', data=user_ratings, palette='viridis')
    plt.title(f"Top {top_n} Rated Movies by User {user_id}")
    plt.xlabel("Rating")
    plt.ylabel("Movie")
    plt.xlim(0, 5)
    plt.show()

# ================= TEST RECOMMENDATIONS =================
def test_recommendation():
    user_id = 196  # Try any user from 1 to 943
    print(f"\nRecommendations for User {user_id}:")
    recs = recommend_movies(user_id, TOP_N)
    for i, (title, rating) in enumerate(recs, 1):
        print(f"{i}. {title} (Predicted: {rating}/5)")
    
    plot_user_ratings(user_id)

# Load model for inference
def load_model():
    with open('svd_recommender.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('movie_dict.pkl', 'rb') as f:
        movies = pickle.load(f)
    return model, movies

# Interactive mode
def interactive_recommend():
    model, movies = load_model()
    print("Movie Recommender System")
    print("Enter user ID (1-943) or 'quit' to exit.")
    
    while True:
        inp = input("\nUser ID: ").strip()
        if inp.lower() == 'quit':
            break
        try:
            user_id = int(inp)
            if user_id < 1 or user_id > 943:
                print("Please enter a valid user ID (1-943).")
                continue
        except:
            print("Invalid input.")
            continue
        
        recs = []
        rated = set(ratings[ratings['user_id'] == user_id]['movie_id'])
        for movie_id in movies.keys():
            if movie_id not in rated:
                pred = model.predict(user_id, movie_id).est
                recs.append((movie_id, pred))
        recs.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\nTop {TOP_N} Recommendations for User {user_id}:")
        for i, (mid, score) in enumerate(recs[:TOP_N]):
            print(f"{i+1}. {movies[mid]} ({score:.2f}/5)")

# =============== RUN ===============
if __name__ == "__main__":
    # First run: train and save
    # Then comment out training and use interactive_recommend()
    
    # test_recommendation()  # Uncomment to test
    interactive_recommend()  # Interactive mode
