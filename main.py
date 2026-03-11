"""
Main Application for Movie Recommendation System
Command-line interface and demonstration of the recommendation system
"""

import os
import sys
import argparse
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIR, MODELS_DIR, DEFAULT_NUM_RECOMMENDATIONS
from src.data_preprocessing import DataLoader, DataPreprocessor
from src.collaborative_filtering import CollaborativeFiltering, MatrixFactorization
from src.content_based_filtering import ContentBasedFiltering
from src.hybrid_recommender import HybridRecommender
from src.utils import (
    get_movie_info, get_user_profile, create_recommendation_report,
    diversity_score, novelty_score
)


class MovieRecommendationSystem:
    """Main class for the Movie Recommendation System"""
    
    def __init__(self, model_type='hybrid'):
        """
        Initialize the recommendation system
        
        Parameters:
        -----------
        model_type : str
            Type of model: 'collaborative', 'content', 'hybrid', or 'matrix_factorization'
        """
        self.model_type = model_type
        self.model = None
        self.movies_df = None
        self.ratings_df = None
        self.data_loader = DataLoader()
        self.is_fitted = False
        
    def load_data(self, download=False):
        """Load or create sample data"""
        try:
            if download:
                self.data_loader.download_movielens_data()
            self.movies_df, self.ratings_df = self.data_loader.load_data()
        except FileNotFoundError:
            print("No dataset found. Creating sample data for demonstration...")
            self.movies_df, self.ratings_df = self.data_loader.create_sample_data(
                n_users=200, n_movies=1000, n_ratings=20000
            )
        
        # Preprocess data
        preprocessor = DataPreprocessor(self.movies_df, self.ratings_df)
        self.movies_df, self.ratings_df = preprocessor.clean_data()
        preprocessor.extract_year_from_title()
        
        print(f"\nData loaded: {len(self.movies_df)} movies, "
              f"{len(self.ratings_df)} ratings, "
              f"{self.ratings_df['userId'].nunique()} users")
        
        return self.movies_df, self.ratings_df
    
    def train(self, train_df=None):
        """Train the recommendation model"""
        if self.movies_df is None:
            self.load_data()
        
        if train_df is None:
            train_df = self.ratings_df
        
        print(f"\nTraining {self.model_type} model...")
        
        if self.model_type == 'collaborative':
            self.model = CollaborativeFiltering(method='item_based', n_neighbors=20)
            self.model.fit(train_df)
            
        elif self.model_type == 'matrix_factorization':
            self.model = MatrixFactorization(n_factors=50, n_epochs=20)
            self.model.fit(train_df)
            
        elif self.model_type == 'content':
            self.model = ContentBasedFiltering(feature_type='combined')
            self.model.fit(self.movies_df, train_df)
            
        else:  # hybrid
            self.model = HybridRecommender(cf_weight=0.6, cb_weight=0.4, use_mf=True)
            self.model.fit(self.movies_df, train_df)
        
        self.is_fitted = True
        print("Training complete!")
        
        return self
    
    def recommend_for_user(self, user_id, n_recommendations=10):
        """Get recommendations for a user"""
        if not self.is_fitted:
            raise ValueError("Model not trained. Call train() first.")
        
        if self.model_type == 'hybrid':
            recs = self.model.recommend(user_id, n_recommendations)
        elif self.model_type == 'content':
            recs = self.model.recommend(user_id, self.ratings_df, n_recommendations)
            recs = [(movie_id, score, 'content-based') for movie_id, score in recs]
        else:
            recs = self.model.recommend(user_id, n_recommendations)
            recs = [(movie_id, score, self.model_type) for movie_id, score in recs]
        
        return recs
    
    def recommend_similar(self, movie_id, n_recommendations=10):
        """Get movies similar to a given movie"""
        if not self.is_fitted:
            raise ValueError("Model not trained. Call train() first.")
        
        if self.model_type == 'hybrid':
            return self.model.get_similar_movies(movie_id, n_recommendations)
        elif self.model_type == 'content':
            return self.model.get_similar_movies(movie_id, n_recommendations)
        else:
            if hasattr(self.model, 'get_similar_movies'):
                return self.model.get_similar_movies(movie_id, n_recommendations)
            else:
                print("Similar movies not available for this model type")
                return []
    
    def search_movies(self, query, n_results=10):
        """Search movies by title"""
        results = self.movies_df[
            self.movies_df['title'].str.lower().str.contains(query.lower(), na=False)
        ].head(n_results)
        
        return results[['movieId', 'title', 'genres']]
    
    def get_user_history(self, user_id):
        """Get user's rating history"""
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        user_movies = user_ratings.merge(
            self.movies_df[['movieId', 'title', 'genres']], 
            on='movieId'
        )
        return user_movies.sort_values('rating', ascending=False)
    
    def get_top_rated_movies(self, n=20, min_ratings=10):
        """Get top rated movies"""
        movie_stats = self.ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        movie_stats.columns = ['movieId', 'avg_rating', 'num_ratings']
        
        # Filter by minimum ratings
        movie_stats = movie_stats[movie_stats['num_ratings'] >= min_ratings]
        
        # Merge with movie info
        top_movies = movie_stats.nlargest(n, 'avg_rating').merge(
            self.movies_df[['movieId', 'title', 'genres']], on='movieId'
        )
        
        return top_movies
    
    def get_popular_movies(self, n=20):
        """Get most popular (most rated) movies"""
        movie_counts = self.ratings_df['movieId'].value_counts().reset_index()
        movie_counts.columns = ['movieId', 'num_ratings']
        
        popular_movies = movie_counts.head(n).merge(
            self.movies_df[['movieId', 'title', 'genres']], on='movieId'
        )
        
        return popular_movies
    
    def save_model(self, filepath=None):
        """Save the trained model"""
        if self.model is not None:
            self.model.save_model(filepath)
    
    def load_model(self, filepath=None):
        """Load a trained model"""
        if self.model is None:
            if self.model_type == 'collaborative':
                self.model = CollaborativeFiltering()
            elif self.model_type == 'matrix_factorization':
                self.model = MatrixFactorization()
            elif self.model_type == 'content':
                self.model = ContentBasedFiltering()
            else:
                self.model = HybridRecommender()
        
        self.model.load_model(filepath)
        self.is_fitted = True


def interactive_demo():
    """Interactive demonstration of the recommendation system"""
    print("\n" + "="*60)
    print("MOVIE RECOMMENDATION SYSTEM - Interactive Demo")
    print("="*60)
    
    # Initialize system
    system = MovieRecommendationSystem(model_type='hybrid')
    system.load_data()
    system.train()
    
    while True:
        print("\n" + "-"*40)
        print("Options:")
        print("1. Get recommendations for a user")
        print("2. Find similar movies")
        print("3. Search movies")
        print("4. View user history")
        print("5. Top rated movies")
        print("6. Popular movies")
        print("7. Exit")
        print("-"*40)
        
        try:
            choice = input("Enter your choice (1-7): ").strip()
            
            if choice == '1':
                user_id = int(input("Enter user ID: "))
                n = int(input("Number of recommendations (default 10): ") or "10")
                
                print(f"\nRecommendations for User {user_id}:")
                print("-"*40)
                
                recs = system.recommend_for_user(user_id, n)
                for i, (movie_id, score, source) in enumerate(recs, 1):
                    movie_info = get_movie_info(system.movies_df, movie_id)
                    if movie_info:
                        print(f"{i}. {movie_info['title']}")
                        print(f"   Genres: {', '.join(movie_info['genres'])}")
                        print(f"   Score: {score:.3f} ({source})")
                
            elif choice == '2':
                query = input("Enter movie title to search: ")
                search_results = system.search_movies(query, 5)
                
                if len(search_results) == 0:
                    print("No movies found.")
                    continue
                
                print("\nSearch results:")
                for i, (_, row) in enumerate(search_results.iterrows(), 1):
                    print(f"{i}. [{row['movieId']}] {row['title']}")
                
                movie_id = int(input("\nEnter movie ID: "))
                n = int(input("Number of similar movies (default 10): ") or "10")
                
                similar = system.recommend_similar(movie_id, n)
                
                print(f"\nMovies similar to '{system.movies_df[system.movies_df['movieId'] == movie_id]['title'].values[0]}':")
                for movie_id, score in similar:
                    movie_info = get_movie_info(system.movies_df, movie_id)
                    if movie_info:
                        print(f"  - {movie_info['title']} (Similarity: {score:.3f})")
                
            elif choice == '3':
                query = input("Enter search query: ")
                n = int(input("Number of results (default 10): ") or "10")
                
                results = system.search_movies(query, n)
                print(f"\nSearch results for '{query}':")
                print(results.to_string())
                
            elif choice == '4':
                user_id = int(input("Enter user ID: "))
                history = system.get_user_history(user_id)
                
                print(f"\nRating history for User {user_id}:")
                print(history[['title', 'genres', 'rating']].head(20).to_string())
                
            elif choice == '5':
                n = int(input("Number of movies (default 20): ") or "20")
                top_movies = system.get_top_rated_movies(n)
                
                print("\nTop Rated Movies:")
                print(top_movies[['title', 'genres', 'avg_rating', 'num_ratings']].to_string())
                
            elif choice == '6':
                n = int(input("Number of movies (default 20): ") or "20")
                popular = system.get_popular_movies(n)
                
                print("\nMost Popular Movies:")
                print(popular[['title', 'genres', 'num_ratings']].to_string())
                
            elif choice == '7':
                print("\nGoodbye!")
                break
                
            else:
                print("Invalid choice. Please try again.")
                
        except ValueError as e:
            print(f"Invalid input: {e}")
        except Exception as e:
            print(f"Error: {e}")


def run_evaluation():
    """Run evaluation of all models"""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Load data
    loader = DataLoader()
    try:
        movies_df, ratings_df = loader.load_data()
    except FileNotFoundError:
        movies_df, ratings_df = loader.create_sample_data()
    
    preprocessor = DataPreprocessor(movies_df, ratings_df)
    movies_df, ratings_df = preprocessor.clean_data()
    train_df, test_df = preprocessor.split_data()
    
    results = {}
    
    # Evaluate Collaborative Filtering
    print("\n1. Evaluating Item-based Collaborative Filtering...")
    cf = CollaborativeFiltering(method='item_based')
    cf.fit(train_df)
    
    # Calculate metrics manually for CF
    cf_hits = 0
    cf_n_users = 0
    for user_id in test_df['userId'].unique()[:100]:  # Sample users
        recs = cf.recommend(user_id, n_recommendations=10)
        rec_movies = set(r[0] for r in recs)
        actual = set(test_df[(test_df['userId'] == user_id) & 
                            (test_df['rating'] >= 4.0)]['movieId'])
        if len(rec_movies & actual) > 0:
            cf_hits += 1
        cf_n_users += 1
    results['Collaborative Filtering'] = {'hit_rate': cf_hits / cf_n_users}
    
    # Evaluate Matrix Factorization
    print("2. Evaluating Matrix Factorization...")
    mf = MatrixFactorization(n_factors=50, n_epochs=10)
    mf.fit(train_df)
    
    mf_hits = 0
    mf_n_users = 0
    for user_id in test_df['userId'].unique()[:100]:
        rated = ratings_df[ratings_df['userId'] == user_id]['movieId'].tolist()
        recs = mf.recommend(user_id, n_recommendations=10, rated_movies=rated)
        rec_movies = set(r[0] for r in recs)
        actual = set(test_df[(test_df['userId'] == user_id) & 
                            (test_df['rating'] >= 4.0)]['movieId'])
        if len(rec_movies & actual) > 0:
            mf_hits += 1
        mf_n_users += 1
    results['Matrix Factorization'] = {'hit_rate': mf_hits / mf_n_users}
    
    # Evaluate Content-Based
    print("3. Evaluating Content-Based Filtering...")
    cb = ContentBasedFiltering(feature_type='combined')
    cb.fit(movies_df, train_df)
    
    cb_hits = 0
    cb_n_users = 0
    for user_id in test_df['userId'].unique()[:100]:
        recs = cb.recommend(user_id, train_df, n_recommendations=10)
        rec_movies = set(r[0] for r in recs)
        actual = set(test_df[(test_df['userId'] == user_id) & 
                            (test_df['rating'] >= 4.0)]['movieId'])
        if len(rec_movies & actual) > 0:
            cb_hits += 1
        cb_n_users += 1
    results['Content-Based'] = {'hit_rate': cb_hits / cb_n_users}
    
    # Evaluate Hybrid
    print("4. Evaluating Hybrid Recommender...")
    hybrid = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
    hybrid.fit(movies_df, train_df)
    metrics = hybrid.evaluate(test_df, k=10)
    results['Hybrid'] = metrics
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    
    return results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Movie Recommendation System')
    parser.add_argument('--mode', type=str, default='demo',
                       choices=['demo', 'train', 'evaluate', 'interactive'],
                       help='Mode to run: demo, train, evaluate, or interactive')
    parser.add_argument('--model', type=str, default='hybrid',
                       choices=['collaborative', 'content', 'hybrid', 'matrix_factorization'],
                       help='Model type to use')
    parser.add_argument('--download', action='store_true',
                       help='Download MovieLens dataset')
    
    args = parser.parse_args()
    
    if args.mode == 'interactive':
        interactive_demo()
        
    elif args.mode == 'evaluate':
        run_evaluation()
        
    elif args.mode == 'demo':
        print("\n" + "="*60)
        print("MOVIE RECOMMENDATION SYSTEM - Demo")
        print("="*60)
        
        # Quick demonstration
        system = MovieRecommendationSystem(model_type=args.model)
        system.load_data(download=args.download)
        system.train()
        
        # Get sample user
        sample_user = system.ratings_df['userId'].iloc[0]
        
        # Get recommendations
        print(f"\n\nSample recommendations for user {sample_user}:")
        print("-"*40)
        
        recs = system.recommend_for_user(sample_user, 10)
        
        for i, (movie_id, score, source) in enumerate(recs[:10], 1):
            movie_info = get_movie_info(system.movies_df, movie_id)
            if movie_info:
                print(f"{i}. {movie_info['title']}")
                print(f"   Genres: {', '.join(movie_info['genres'])}")
                print(f"   Score: {score:.3f} ({source})\n")
        
        # Show similar movies
        sample_movie = system.movies_df['movieId'].iloc[0]
        sample_title = system.movies_df.iloc[0]['title']
        
        print(f"\nMovies similar to '{sample_title}':")
        print("-"*40)
        
        similar = system.recommend_similar(sample_movie, 5)
        for movie_id, sim_score in similar:
            movie_info = get_movie_info(system.movies_df, movie_id)
            if movie_info:
                print(f"  - {movie_info['title']} (Similarity: {sim_score:.3f})")
        
    else:  # train
        system = MovieRecommendationSystem(model_type=args.model)
        system.load_data(download=args.download)
        system.train()
        system.save_model()
        print("Model trained and saved!")


if __name__ == "__main__":
    main()
