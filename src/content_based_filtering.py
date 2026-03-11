"""
Content-Based Filtering Module for Movie Recommendation System
Uses movie features (genres, descriptions, etc.) to recommend similar movies
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.preprocessing import normalize
import joblib
import os
import sys
import re

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CONTENT_BASED_PARAMS, MODELS_DIR


class ContentBasedFiltering:
    """
    Content-Based Filtering Recommender
    Uses movie metadata to find similar movies and make recommendations
    """
    
    def __init__(self, feature_type='combined'):
        """
        Initialize the content-based filtering model
        
        Parameters:
        -----------
        feature_type : str
            Type of features to use: 'genres', 'text', or 'combined'
        """
        self.feature_type = feature_type
        self.movies_df = None
        self.feature_matrix = None
        self.similarity_matrix = None
        self.tfidf_vectorizer = None
        self.movie_mapper = {}
        self.movie_inv_mapper = {}
        
    def _preprocess_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _create_genre_features(self, movies_df):
        """Create feature matrix from genres"""
        # One-hot encode genres
        genres_split = movies_df['genres'].str.get_dummies(sep='|')
        return genres_split.values
    
    def _create_text_features(self, movies_df):
        """Create feature matrix from text (title + genres)"""
        # Combine title and genres for text features
        movies_df = movies_df.copy()
        
        # Clean title
        movies_df['clean_title'] = movies_df['title'].apply(self._preprocess_text)
        
        # Process genres (replace | with space)
        movies_df['clean_genres'] = movies_df['genres'].str.replace('|', ' ', regex=False)
        movies_df['clean_genres'] = movies_df['clean_genres'].apply(self._preprocess_text)
        
        # Combine features
        movies_df['combined_features'] = (
            movies_df['clean_title'] + ' ' + 
            movies_df['clean_genres'] + ' ' +
            movies_df['clean_genres']  # Weight genres more
        )
        
        # Create TF-IDF features
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=CONTENT_BASED_PARAMS['max_features'],
            ngram_range=CONTENT_BASED_PARAMS['ngram_range'],
            min_df=CONTENT_BASED_PARAMS['min_df'],
            stop_words=CONTENT_BASED_PARAMS['stop_words']
        )
        
        feature_matrix = self.tfidf_vectorizer.fit_transform(
            movies_df['combined_features'].fillna('')
        )
        
        return feature_matrix
    
    def _create_combined_features(self, movies_df):
        """Create combined feature matrix (genres + text)"""
        # Get genre features
        genre_features = self._create_genre_features(movies_df)
        genre_features_normalized = normalize(genre_features, norm='l2')
        
        # Get text features
        text_features = self._create_text_features(movies_df)
        text_features_normalized = normalize(text_features, norm='l2')
        
        # Combine (weight genres slightly more)
        combined = np.hstack([
            genre_features_normalized * 0.6,
            text_features_normalized.toarray() * 0.4
        ])
        
        return combined
    
    def fit(self, movies_df, ratings_df=None):
        """
        Fit the content-based model
        
        Parameters:
        -----------
        movies_df : pd.DataFrame
            DataFrame with movie information (movieId, title, genres)
        ratings_df : pd.DataFrame (optional)
            DataFrame with ratings (used to weight popular movies)
        """
        print(f"Fitting content-based model with {self.feature_type} features...")
        
        self.movies_df = movies_df.copy().reset_index(drop=True)
        
        # Create mappings
        for idx, movie_id in enumerate(self.movies_df['movieId']):
            self.movie_mapper[movie_id] = idx
            self.movie_inv_mapper[idx] = movie_id
        
        # Create feature matrix based on type
        if self.feature_type == 'genres':
            self.feature_matrix = self._create_genre_features(self.movies_df)
        elif self.feature_type == 'text':
            self.feature_matrix = self._create_text_features(self.movies_df)
        else:  # combined
            self.feature_matrix = self._create_combined_features(self.movies_df)
        
        # Compute similarity matrix
        print("Computing similarity matrix...")
        if hasattr(self.feature_matrix, 'toarray'):
            self.similarity_matrix = cosine_similarity(self.feature_matrix)
        else:
            self.similarity_matrix = cosine_similarity(self.feature_matrix)
        
        # If ratings provided, incorporate popularity
        if ratings_df is not None:
            movie_popularity = ratings_df.groupby('movieId').agg({
                'rating': ['count', 'mean']
            }).reset_index()
            movie_popularity.columns = ['movieId', 'num_ratings', 'avg_rating']
            
            # Merge with movies
            self.movies_df = self.movies_df.merge(
                movie_popularity, on='movieId', how='left'
            )
            self.movies_df['num_ratings'] = self.movies_df['num_ratings'].fillna(0)
            self.movies_df['avg_rating'] = self.movies_df['avg_rating'].fillna(
                ratings_df['rating'].mean()
            )
        
        print(f"Model fitted with {len(self.movies_df)} movies")
        return self
    
    def get_similar_movies(self, movie_id, n=10):
        """
        Get movies similar to a given movie
        
        Parameters:
        -----------
        movie_id : int
            Movie ID
        n : int
            Number of similar movies to return
            
        Returns:
        --------
        list : List of (movie_id, similarity_score) tuples
        """
        if movie_id not in self.movie_mapper:
            print(f"Movie {movie_id} not found")
            return []
        
        idx = self.movie_mapper[movie_id]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        
        # Sort by similarity (excluding itself)
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
        
        similar_movies = []
        for movie_idx, score in sim_scores:
            similar_movies.append((self.movie_inv_mapper[movie_idx], score))
        
        return similar_movies
    
    def recommend_for_movie(self, movie_id, n_recommendations=10):
        """
        Recommend movies similar to a given movie
        
        Parameters:
        -----------
        movie_id : int
            Movie ID
        n_recommendations : int
            Number of recommendations
            
        Returns:
        --------
        pd.DataFrame : DataFrame with recommended movies
        """
        similar = self.get_similar_movies(movie_id, n_recommendations)
        
        if not similar:
            return pd.DataFrame()
        
        movie_ids = [m[0] for m in similar]
        scores = [m[1] for m in similar]
        
        recommendations = self.movies_df[
            self.movies_df['movieId'].isin(movie_ids)
        ][['movieId', 'title', 'genres']].copy()
        
        # Add similarity scores
        score_map = dict(zip(movie_ids, scores))
        recommendations['similarity_score'] = recommendations['movieId'].map(score_map)
        recommendations = recommendations.sort_values('similarity_score', ascending=False)
        
        return recommendations
    
    def recommend(self, user_id, ratings_df, n_recommendations=10, 
                  min_rating=3.5):
        """
        Generate recommendations based on user's rating history
        
        Parameters:
        -----------
        user_id : int
            User ID
        ratings_df : pd.DataFrame
            DataFrame with user ratings
        n_recommendations : int
            Number of recommendations
        min_rating : float
            Minimum rating to consider a movie as liked
            
        Returns:
        --------
        list : List of (movie_id, score) tuples
        """
        # Get user's highly rated movies
        user_ratings = ratings_df[ratings_df['userId'] == user_id]
        
        if len(user_ratings) == 0:
            print(f"No ratings found for user {user_id}")
            return []
        
        liked_movies = user_ratings[user_ratings['rating'] >= min_rating]['movieId'].tolist()
        
        if len(liked_movies) == 0:
            # Use all rated movies if none highly rated
            liked_movies = user_ratings['movieId'].tolist()
        
        # Get all rated movies to exclude
        rated_movies = set(user_ratings['movieId'].tolist())
        
        # Calculate average similarity to liked movies for each movie
        candidate_scores = {}
        
        for movie_id in self.movies_df['movieId']:
            if movie_id in rated_movies:
                continue
            
            if movie_id not in self.movie_mapper:
                continue
            
            # Calculate similarity to liked movies
            movie_idx = self.movie_mapper[movie_id]
            similarities = []
            
            for liked_id in liked_movies:
                if liked_id in self.movie_mapper:
                    liked_idx = self.movie_mapper[liked_id]
                    similarities.append(self.similarity_matrix[movie_idx, liked_idx])
            
            if similarities:
                # Weight by user's rating
                weighted_sim = 0
                weight_sum = 0
                for i, liked_id in enumerate(liked_movies):
                    if liked_id in self.movie_mapper:
                        rating = user_ratings[
                            user_ratings['movieId'] == liked_id
                        ]['rating'].values[0]
                        liked_idx = self.movie_mapper[liked_id]
                        sim = self.similarity_matrix[movie_idx, liked_idx]
                        weighted_sim += sim * rating
                        weight_sum += rating
                
                if weight_sum > 0:
                    candidate_scores[movie_id] = weighted_sim / weight_sum
        
        # Sort by score
        sorted_candidates = sorted(
            candidate_scores.items(), key=lambda x: x[1], reverse=True
        )
        
        return sorted_candidates[:n_recommendations]
    
    def get_genre_recommendations(self, genres, n_recommendations=10, 
                                   exclude_movies=None):
        """
        Get recommendations based on genres
        
        Parameters:
        -----------
        genres : list
            List of genres to match
        n_recommendations : int
            Number of recommendations
        exclude_movies : list
            List of movie IDs to exclude
            
        Returns:
        --------
        pd.DataFrame : DataFrame with recommended movies
        """
        if exclude_movies is None:
            exclude_movies = []
        
        # Create query vector
        target_genres = set(g.lower() for g in genres)
        
        scores = []
        for idx, row in self.movies_df.iterrows():
            if row['movieId'] in exclude_movies:
                scores.append(0)
                continue
            
            movie_genres = set(g.lower() for g in row['genres'].split('|'))
            
            # Calculate Jaccard similarity
            intersection = len(target_genres & movie_genres)
            union = len(target_genres | movie_genres)
            
            if union > 0:
                scores.append(intersection / union)
            else:
                scores.append(0)
        
        self.movies_df = self.movies_df.copy()
        self.movies_df['genre_score'] = scores
        
        recommendations = self.movies_df[
            self.movies_df['genre_score'] > 0
        ].nlargest(n_recommendations, 'genre_score')[
            ['movieId', 'title', 'genres', 'genre_score']
        ]
        
        return recommendations
    
    def search_movies(self, query, n_results=10):
        """
        Search for movies by title
        
        Parameters:
        -----------
        query : str
            Search query
        n_results : int
            Number of results to return
            
        Returns:
        --------
        pd.DataFrame : DataFrame with matching movies
        """
        query = query.lower()
        
        # Simple title matching
        matches = self.movies_df[
            self.movies_df['title'].str.lower().str.contains(query, na=False)
        ].head(n_results)
        
        return matches[['movieId', 'title', 'genres']]
    
    def save_model(self, filepath=None):
        """Save model to disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'content_based.joblib')
        
        model_data = {
            'feature_type': self.feature_type,
            'movies_df': self.movies_df,
            'feature_matrix': self.feature_matrix,
            'similarity_matrix': self.similarity_matrix,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'movie_mapper': self.movie_mapper,
            'movie_inv_mapper': self.movie_inv_mapper
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath=None):
        """Load model from disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'content_based.joblib')
        
        model_data = joblib.load(filepath)
        
        self.feature_type = model_data['feature_type']
        self.movies_df = model_data['movies_df']
        self.feature_matrix = model_data['feature_matrix']
        self.similarity_matrix = model_data['similarity_matrix']
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.movie_mapper = model_data['movie_mapper']
        self.movie_inv_mapper = model_data['movie_inv_mapper']
        
        print(f"Model loaded from {filepath}")
        return self


def main():
    """Test content-based filtering"""
    from data_preprocessing import DataLoader, DataPreprocessor
    
    # Load data
    loader = DataLoader()
    try:
        movies_df, ratings_df = loader.load_data()
    except FileNotFoundError:
        movies_df, ratings_df = loader.create_sample_data()
    
    # Preprocess
    preprocessor = DataPreprocessor(movies_df, ratings_df)
    movies_df, ratings_df = preprocessor.clean_data()
    
    # Test content-based filtering
    print("\n" + "="*50)
    print("Testing Content-Based Filtering")
    print("="*50)
    
    cb = ContentBasedFiltering(feature_type='combined')
    cb.fit(movies_df, ratings_df)
    
    # Get similar movies
    sample_movie = movies_df['movieId'].iloc[0]
    movie_title = movies_df[movies_df['movieId'] == sample_movie]['title'].values[0]
    
    print(f"\nMovies similar to '{movie_title}':")
    similar = cb.get_similar_movies(sample_movie, n=5)
    for movie_id, score in similar:
        title = movies_df[movies_df['movieId'] == movie_id]['title'].values[0]
        print(f"  {title}: {score:.3f}")
    
    # Get recommendations for a user
    user_id = ratings_df['userId'].iloc[0]
    recommendations = cb.recommend(user_id, ratings_df, n_recommendations=5)
    
    print(f"\nTop 5 content-based recommendations for user {user_id}:")
    for movie_id, score in recommendations:
        title = movies_df[movies_df['movieId'] == movie_id]['title'].values[0]
        print(f"  {title}: {score:.3f}")
    
    # Genre-based recommendations
    print("\nGenre-based recommendations for 'Action' and 'Sci-Fi':")
    genre_recs = cb.get_genre_recommendations(['Action', 'Sci-Fi'], n_recommendations=5)
    print(genre_recs.to_string())


if __name__ == "__main__":
    main()
