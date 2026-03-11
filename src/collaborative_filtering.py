"""
Collaborative Filtering Module for Movie Recommendation System
Implements User-based and Item-based collaborative filtering algorithms
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import joblib
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import COLLABORATIVE_FILTERING_PARAMS, MODELS_DIR


class CollaborativeFiltering:
    """
    Collaborative Filtering Recommender
    Supports both user-based and item-based approaches
    """
    
    def __init__(self, method='item_based', n_neighbors=20, metric='cosine'):
        """
        Initialize the collaborative filtering model
        
        Parameters:
        -----------
        method : str
            'user_based' or 'item_based'
        n_neighbors : int
            Number of neighbors to consider
        metric : str
            Similarity metric ('cosine', 'euclidean', 'pearson')
        """
        self.method = method
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.model = None
        self.user_movie_matrix = None
        self.movie_user_matrix = None
        self.user_mapper = {}
        self.movie_mapper = {}
        self.user_inv_mapper = {}
        self.movie_inv_mapper = {}
        self.global_mean = 0
        
    def fit(self, ratings_df):
        """
        Fit the collaborative filtering model
        
        Parameters:
        -----------
        ratings_df : pd.DataFrame
            DataFrame with columns: userId, movieId, rating
        """
        print(f"Fitting {self.method} collaborative filtering model...")
        
        # Store global mean for predictions
        self.global_mean = ratings_df['rating'].mean()
        
        # Create mappings
        user_ids = ratings_df['userId'].unique()
        movie_ids = ratings_df['movieId'].unique()
        
        self.user_mapper = {user: idx for idx, user in enumerate(user_ids)}
        self.movie_mapper = {movie: idx for idx, movie in enumerate(movie_ids)}
        self.user_inv_mapper = {idx: user for user, idx in self.user_mapper.items()}
        self.movie_inv_mapper = {idx: movie for movie, idx in self.movie_mapper.items()}
        
        # Create user-movie matrix
        user_indices = [self.user_mapper[u] for u in ratings_df['userId']]
        movie_indices = [self.movie_mapper[m] for m in ratings_df['movieId']]
        ratings = ratings_df['rating'].values
        
        n_users = len(self.user_mapper)
        n_movies = len(self.movie_mapper)
        
        self.user_movie_matrix = csr_matrix(
            (ratings, (user_indices, movie_indices)),
            shape=(n_users, n_movies)
        )
        
        self.movie_user_matrix = self.user_movie_matrix.T.tocsr()
        
        # Fit nearest neighbors model
        if self.method == 'item_based':
            self.model = NearestNeighbors(
                n_neighbors=min(self.n_neighbors + 1, n_movies),
                metric=self.metric,
                algorithm='brute'
            )
            self.model.fit(self.movie_user_matrix)
        else:  # user_based
            self.model = NearestNeighbors(
                n_neighbors=min(self.n_neighbors + 1, n_users),
                metric=self.metric,
                algorithm='brute'
            )
            self.model.fit(self.user_movie_matrix)
        
        print(f"Model fitted with {n_users} users and {n_movies} movies")
        return self
    
    def _get_similar_items(self, movie_idx, n=10):
        """Get n most similar items to a given movie"""
        distances, indices = self.model.kneighbors(
            self.movie_user_matrix[movie_idx].reshape(1, -1),
            n_neighbors=n + 1
        )
        # Exclude the movie itself
        similar_indices = indices.flatten()[1:]
        similar_distances = distances.flatten()[1:]
        
        return similar_indices, similar_distances
    
    def _get_similar_users(self, user_idx, n=10):
        """Get n most similar users to a given user"""
        distances, indices = self.model.kneighbors(
            self.user_movie_matrix[user_idx].reshape(1, -1),
            n_neighbors=n + 1
        )
        # Exclude the user itself
        similar_indices = indices.flatten()[1:]
        similar_distances = distances.flatten()[1:]
        
        return similar_indices, similar_distances
    
    def predict_rating(self, user_id, movie_id):
        """
        Predict rating for a user-movie pair
        
        Parameters:
        -----------
        user_id : int
            User ID
        movie_id : int
            Movie ID
            
        Returns:
        --------
        float : Predicted rating
        """
        if user_id not in self.user_mapper or movie_id not in self.movie_mapper:
            return self.global_mean
        
        user_idx = self.user_mapper[user_id]
        movie_idx = self.movie_mapper[movie_id]
        
        if self.method == 'item_based':
            # Get similar items
            similar_indices, distances = self._get_similar_items(movie_idx)
            
            # Get user's ratings for similar items
            user_ratings = self.user_movie_matrix[user_idx].toarray().flatten()
            
            # Calculate weighted average
            weights = 1 - distances  # Convert distances to similarities
            weighted_sum = 0
            weight_sum = 0
            
            for idx, weight in zip(similar_indices, weights):
                if user_ratings[idx] > 0:
                    weighted_sum += weight * user_ratings[idx]
                    weight_sum += weight
            
            if weight_sum > 0:
                return weighted_sum / weight_sum
            else:
                return self.global_mean
                
        else:  # user_based
            # Get similar users
            similar_indices, distances = self._get_similar_users(user_idx)
            
            # Get similar users' ratings for the movie
            weights = 1 - distances
            weighted_sum = 0
            weight_sum = 0
            
            for idx, weight in zip(similar_indices, weights):
                rating = self.user_movie_matrix[idx, movie_idx]
                if rating > 0:
                    weighted_sum += weight * rating
                    weight_sum += weight
            
            if weight_sum > 0:
                return weighted_sum / weight_sum
            else:
                return self.global_mean
    
    def recommend(self, user_id, n_recommendations=10, exclude_rated=True):
        """
        Generate movie recommendations for a user
        
        Parameters:
        -----------
        user_id : int
            User ID
        n_recommendations : int
            Number of recommendations to generate
        exclude_rated : bool
            Whether to exclude already rated movies
            
        Returns:
        --------
        list : List of (movie_id, predicted_rating) tuples
        """
        if user_id not in self.user_mapper:
            print(f"User {user_id} not found in training data")
            return []
        
        user_idx = self.user_mapper[user_id]
        user_ratings = self.user_movie_matrix[user_idx].toarray().flatten()
        
        # Get movies to consider
        if exclude_rated:
            candidate_movies = np.where(user_ratings == 0)[0]
        else:
            candidate_movies = range(len(self.movie_mapper))
        
        # Predict ratings for candidate movies
        predictions = []
        for movie_idx in candidate_movies:
            movie_id = self.movie_inv_mapper[movie_idx]
            pred_rating = self.predict_rating(user_id, movie_id)
            predictions.append((movie_id, pred_rating))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n_recommendations]
    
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
        
        movie_idx = self.movie_mapper[movie_id]
        
        if self.method == 'item_based':
            similar_indices, distances = self._get_similar_items(movie_idx, n)
        else:
            # For user-based, compute item similarity matrix
            item_similarity = cosine_similarity(self.movie_user_matrix)
            similar_indices = np.argsort(item_similarity[movie_idx])[::-1][1:n+1]
            distances = 1 - item_similarity[movie_idx][similar_indices]
        
        similar_movies = []
        for idx, dist in zip(similar_indices, distances):
            similar_movies.append((self.movie_inv_mapper[idx], 1 - dist))
        
        return similar_movies
    
    def save_model(self, filepath=None):
        """Save the model to disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, f'collaborative_{self.method}.joblib')
        
        model_data = {
            'method': self.method,
            'n_neighbors': self.n_neighbors,
            'metric': self.metric,
            'model': self.model,
            'user_movie_matrix': self.user_movie_matrix,
            'movie_user_matrix': self.movie_user_matrix,
            'user_mapper': self.user_mapper,
            'movie_mapper': self.movie_mapper,
            'user_inv_mapper': self.user_inv_mapper,
            'movie_inv_mapper': self.movie_inv_mapper,
            'global_mean': self.global_mean
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath=None):
        """Load the model from disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, f'collaborative_{self.method}.joblib')
        
        model_data = joblib.load(filepath)
        
        self.method = model_data['method']
        self.n_neighbors = model_data['n_neighbors']
        self.metric = model_data['metric']
        self.model = model_data['model']
        self.user_movie_matrix = model_data['user_movie_matrix']
        self.movie_user_matrix = model_data['movie_user_matrix']
        self.user_mapper = model_data['user_mapper']
        self.movie_mapper = model_data['movie_mapper']
        self.user_inv_mapper = model_data['user_inv_mapper']
        self.movie_inv_mapper = model_data['movie_inv_mapper']
        self.global_mean = model_data['global_mean']
        
        print(f"Model loaded from {filepath}")
        return self


class MatrixFactorization:
    """
    Matrix Factorization using SVD for collaborative filtering
    """
    
    def __init__(self, n_factors=100, n_epochs=20, learning_rate=0.005, 
                 regularization=0.02, random_state=42):
        """
        Initialize Matrix Factorization model
        
        Parameters:
        -----------
        n_factors : int
            Number of latent factors
        n_epochs : int
            Number of training epochs
        learning_rate : float
            Learning rate for SGD
        regularization : float
            Regularization parameter
        random_state : int
            Random seed
        """
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.random_state = random_state
        
        self.user_factors = None
        self.item_factors = None
        self.user_biases = None
        self.item_biases = None
        self.global_mean = 0
        self.user_mapper = {}
        self.movie_mapper = {}
        self.user_inv_mapper = {}
        self.movie_inv_mapper = {}
        
    def fit(self, ratings_df):
        """
        Train the matrix factorization model using SGD
        
        Parameters:
        -----------
        ratings_df : pd.DataFrame
            DataFrame with columns: userId, movieId, rating
        """
        print("Training Matrix Factorization model...")
        
        np.random.seed(self.random_state)
        
        # Create mappings
        user_ids = ratings_df['userId'].unique()
        movie_ids = ratings_df['movieId'].unique()
        
        self.user_mapper = {user: idx for idx, user in enumerate(user_ids)}
        self.movie_mapper = {movie: idx for idx, movie in enumerate(movie_ids)}
        self.user_inv_mapper = {idx: user for user, idx in self.user_mapper.items()}
        self.movie_inv_mapper = {idx: movie for movie, idx in self.movie_mapper.items()}
        
        n_users = len(self.user_mapper)
        n_movies = len(self.movie_mapper)
        
        # Initialize factors and biases
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (n_movies, self.n_factors))
        self.user_biases = np.zeros(n_users)
        self.item_biases = np.zeros(n_movies)
        self.global_mean = ratings_df['rating'].mean()
        
        # Training data
        users = np.array([self.user_mapper[u] for u in ratings_df['userId']])
        items = np.array([self.movie_mapper[m] for m in ratings_df['movieId']])
        ratings = ratings_df['rating'].values
        
        # SGD training
        for epoch in range(self.n_epochs):
            # Shuffle data
            indices = np.random.permutation(len(ratings))
            
            total_error = 0
            for idx in indices:
                u, i, r = users[idx], items[idx], ratings[idx]
                
                # Predict
                pred = (self.global_mean + 
                       self.user_biases[u] + 
                       self.item_biases[i] + 
                       np.dot(self.user_factors[u], self.item_factors[i]))
                
                error = r - pred
                total_error += error ** 2
                
                # Update biases
                self.user_biases[u] += self.learning_rate * (
                    error - self.regularization * self.user_biases[u])
                self.item_biases[i] += self.learning_rate * (
                    error - self.regularization * self.item_biases[i])
                
                # Update factors
                user_factor_old = self.user_factors[u].copy()
                self.user_factors[u] += self.learning_rate * (
                    error * self.item_factors[i] - 
                    self.regularization * self.user_factors[u])
                self.item_factors[i] += self.learning_rate * (
                    error * user_factor_old - 
                    self.regularization * self.item_factors[i])
            
            rmse = np.sqrt(total_error / len(ratings))
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{self.n_epochs}, RMSE: {rmse:.4f}")
        
        print("Training complete!")
        return self
    
    def predict_rating(self, user_id, movie_id):
        """Predict rating for a user-movie pair"""
        if user_id not in self.user_mapper:
            return self.global_mean
        if movie_id not in self.movie_mapper:
            return self.global_mean
        
        u = self.user_mapper[user_id]
        i = self.movie_mapper[movie_id]
        
        pred = (self.global_mean + 
               self.user_biases[u] + 
               self.item_biases[i] + 
               np.dot(self.user_factors[u], self.item_factors[i]))
        
        # Clip to valid rating range
        return np.clip(pred, 0.5, 5.0)
    
    def recommend(self, user_id, n_recommendations=10, exclude_rated=True, 
                  rated_movies=None):
        """Generate recommendations for a user"""
        if user_id not in self.user_mapper:
            print(f"User {user_id} not found")
            return []
        
        u = self.user_mapper[user_id]
        
        # Calculate predicted ratings for all movies
        predictions = (self.global_mean + 
                      self.user_biases[u] + 
                      self.item_biases + 
                      np.dot(self.item_factors, self.user_factors[u]))
        
        # Get top recommendations
        if exclude_rated and rated_movies is not None:
            rated_indices = [self.movie_mapper[m] for m in rated_movies 
                           if m in self.movie_mapper]
            predictions[rated_indices] = -np.inf
        
        top_indices = np.argsort(predictions)[::-1][:n_recommendations]
        
        recommendations = []
        for idx in top_indices:
            movie_id = self.movie_inv_mapper[idx]
            pred_rating = np.clip(predictions[idx], 0.5, 5.0)
            recommendations.append((movie_id, pred_rating))
        
        return recommendations
    
    def save_model(self, filepath=None):
        """Save model to disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'matrix_factorization.joblib')
        
        model_data = {
            'n_factors': self.n_factors,
            'user_factors': self.user_factors,
            'item_factors': self.item_factors,
            'user_biases': self.user_biases,
            'item_biases': self.item_biases,
            'global_mean': self.global_mean,
            'user_mapper': self.user_mapper,
            'movie_mapper': self.movie_mapper,
            'user_inv_mapper': self.user_inv_mapper,
            'movie_inv_mapper': self.movie_inv_mapper
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath=None):
        """Load model from disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'matrix_factorization.joblib')
        
        model_data = joblib.load(filepath)
        
        self.n_factors = model_data['n_factors']
        self.user_factors = model_data['user_factors']
        self.item_factors = model_data['item_factors']
        self.user_biases = model_data['user_biases']
        self.item_biases = model_data['item_biases']
        self.global_mean = model_data['global_mean']
        self.user_mapper = model_data['user_mapper']
        self.movie_mapper = model_data['movie_mapper']
        self.user_inv_mapper = model_data['user_inv_mapper']
        self.movie_inv_mapper = model_data['movie_inv_mapper']
        
        print(f"Model loaded from {filepath}")
        return self


def main():
    """Test collaborative filtering models"""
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
    train_df, test_df = preprocessor.split_data()
    
    # Test Item-based CF
    print("\n" + "="*50)
    print("Testing Item-based Collaborative Filtering")
    print("="*50)
    
    cf_item = CollaborativeFiltering(method='item_based', n_neighbors=20)
    cf_item.fit(train_df)
    
    # Get recommendations for a user
    user_id = train_df['userId'].iloc[0]
    recommendations = cf_item.recommend(user_id, n_recommendations=5)
    print(f"\nTop 5 recommendations for user {user_id}:")
    for movie_id, pred_rating in recommendations:
        movie_title = movies_df[movies_df['movieId'] == movie_id]['title'].values
        title = movie_title[0] if len(movie_title) > 0 else "Unknown"
        print(f"  {title}: {pred_rating:.2f}")
    
    # Test Matrix Factorization
    print("\n" + "="*50)
    print("Testing Matrix Factorization")
    print("="*50)
    
    mf = MatrixFactorization(n_factors=50, n_epochs=20)
    mf.fit(train_df)
    
    recommendations = mf.recommend(user_id, n_recommendations=5)
    print(f"\nTop 5 recommendations for user {user_id}:")
    for movie_id, pred_rating in recommendations:
        movie_title = movies_df[movies_df['movieId'] == movie_id]['title'].values
        title = movie_title[0] if len(movie_title) > 0 else "Unknown"
        print(f"  {title}: {pred_rating:.2f}")


if __name__ == "__main__":
    main()
