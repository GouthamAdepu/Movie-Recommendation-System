"""
Hybrid Recommender Module for Movie Recommendation System
Combines collaborative filtering and content-based filtering approaches
"""

import numpy as np
import pandas as pd
import joblib
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import HYBRID_WEIGHTS, MODELS_DIR, DEFAULT_NUM_RECOMMENDATIONS

from src.collaborative_filtering import CollaborativeFiltering, MatrixFactorization
from src.content_based_filtering import ContentBasedFiltering


class HybridRecommender:
    """
    Hybrid Recommender System
    Combines multiple recommendation approaches for better results
    """
    
    def __init__(self, cf_weight=0.5, cb_weight=0.5, use_mf=True):
        """
        Initialize the hybrid recommender
        
        Parameters:
        -----------
        cf_weight : float
            Weight for collaborative filtering (0 to 1)
        cb_weight : float
            Weight for content-based filtering (0 to 1)
        use_mf : bool
            Whether to use Matrix Factorization (True) or KNN-based CF (False)
        """
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.use_mf = use_mf
        
        # Initialize models
        if use_mf:
            self.cf_model = MatrixFactorization(n_factors=50, n_epochs=20)
        else:
            self.cf_model = CollaborativeFiltering(method='item_based')
        
        self.cb_model = ContentBasedFiltering(feature_type='combined')
        
        self.movies_df = None
        self.ratings_df = None
        self.is_fitted = False
        
    def fit(self, movies_df, ratings_df):
        """
        Fit both models
        
        Parameters:
        -----------
        movies_df : pd.DataFrame
            DataFrame with movie information
        ratings_df : pd.DataFrame
            DataFrame with ratings
        """
        print("Fitting Hybrid Recommender...")
        print("="*50)
        
        self.movies_df = movies_df.copy()
        self.ratings_df = ratings_df.copy()
        
        # Fit collaborative filtering
        print("\n1. Fitting Collaborative Filtering model...")
        self.cf_model.fit(ratings_df)
        
        # Fit content-based filtering
        print("\n2. Fitting Content-Based model...")
        self.cb_model.fit(movies_df, ratings_df)
        
        self.is_fitted = True
        print("\nHybrid model fitting complete!")
        return self
    
    def _normalize_scores(self, scores):
        """Normalize scores to [0, 1] range"""
        if len(scores) == 0:
            return []
        
        min_score = min(s for _, s in scores)
        max_score = max(s for _, s in scores)
        
        if max_score == min_score:
            return [(movie_id, 0.5) for movie_id, _ in scores]
        
        normalized = [
            (movie_id, (score - min_score) / (max_score - min_score))
            for movie_id, score in scores
        ]
        return normalized
    
    def recommend(self, user_id, n_recommendations=10, strategy='weighted'):
        """
        Generate hybrid recommendations
        
        Parameters:
        -----------
        user_id : int
            User ID
        n_recommendations : int
            Number of recommendations
        strategy : str
            Combination strategy: 'weighted', 'switching', 'cascade', or 'feature'
            
        Returns:
        --------
        list : List of (movie_id, score, source) tuples
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if strategy == 'weighted':
            return self._weighted_recommend(user_id, n_recommendations)
        elif strategy == 'switching':
            return self._switching_recommend(user_id, n_recommendations)
        elif strategy == 'cascade':
            return self._cascade_recommend(user_id, n_recommendations)
        else:
            return self._weighted_recommend(user_id, n_recommendations)
    
    def _weighted_recommend(self, user_id, n_recommendations):
        """
        Weighted combination of CF and CB recommendations
        """
        # Get user's rated movies
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        rated_movies = set(user_ratings['movieId'].tolist())
        
        # Get CF recommendations (more than needed for combination)
        n_candidates = n_recommendations * 3
        cf_recs = self.cf_model.recommend(
            user_id, 
            n_recommendations=n_candidates,
            exclude_rated=True,
            rated_movies=list(rated_movies) if hasattr(self.cf_model, 'predict_rating') and self.use_mf else None
        )
        
        # Get CB recommendations
        cb_recs = self.cb_model.recommend(
            user_id, 
            self.ratings_df, 
            n_recommendations=n_candidates
        )
        
        # Normalize scores
        cf_recs_norm = self._normalize_scores(cf_recs)
        cb_recs_norm = self._normalize_scores(cb_recs)
        
        # Create score dictionaries
        cf_scores = {movie_id: score for movie_id, score in cf_recs_norm}
        cb_scores = {movie_id: score for movie_id, score in cb_recs_norm}
        
        # Combine scores
        all_movies = set(cf_scores.keys()) | set(cb_scores.keys())
        combined_scores = {}
        
        for movie_id in all_movies:
            cf_score = cf_scores.get(movie_id, 0)
            cb_score = cb_scores.get(movie_id, 0)
            
            # Weighted combination
            combined = (self.cf_weight * cf_score + self.cb_weight * cb_score)
            
            # Determine primary source
            if movie_id in cf_scores and movie_id in cb_scores:
                source = 'hybrid'
            elif movie_id in cf_scores:
                source = 'collaborative'
            else:
                source = 'content-based'
            
            combined_scores[movie_id] = (combined, source)
        
        # Sort by combined score
        sorted_recs = sorted(
            combined_scores.items(), 
            key=lambda x: x[1][0], 
            reverse=True
        )
        
        # Return top recommendations
        return [
            (movie_id, score, source) 
            for movie_id, (score, source) in sorted_recs[:n_recommendations]
        ]
    
    def _switching_recommend(self, user_id, n_recommendations):
        """
        Switching hybrid: Use CF if user has enough ratings, else use CB
        """
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        
        # Threshold for "enough" ratings
        min_ratings = 10
        
        if len(user_ratings) >= min_ratings:
            # Use collaborative filtering
            recs = self.cf_model.recommend(user_id, n_recommendations)
            return [(movie_id, score, 'collaborative') for movie_id, score in recs]
        else:
            # Use content-based filtering
            recs = self.cb_model.recommend(user_id, self.ratings_df, n_recommendations)
            return [(movie_id, score, 'content-based') for movie_id, score in recs]
    
    def _cascade_recommend(self, user_id, n_recommendations):
        """
        Cascade hybrid: Use CF first, then refine with CB
        """
        # Get more CF candidates
        n_candidates = n_recommendations * 3
        cf_recs = self.cf_model.recommend(user_id, n_recommendations=n_candidates)
        
        if len(cf_recs) == 0:
            # Fall back to CB
            recs = self.cb_model.recommend(user_id, self.ratings_df, n_recommendations)
            return [(movie_id, score, 'content-based') for movie_id, score in recs]
        
        # Get user's liked movies for CB scoring
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        liked_movies = user_ratings[user_ratings['rating'] >= 3.5]['movieId'].tolist()
        
        # Re-rank CF candidates using CB similarity
        refined_recs = []
        for movie_id, cf_score in cf_recs:
            # Calculate average content similarity to liked movies
            cb_similarities = []
            for liked_id in liked_movies:
                similar = self.cb_model.get_similar_movies(liked_id, n=100)
                for sim_movie, sim_score in similar:
                    if sim_movie == movie_id:
                        cb_similarities.append(sim_score)
                        break
            
            if cb_similarities:
                avg_cb_sim = np.mean(cb_similarities)
            else:
                avg_cb_sim = 0
            
            # Combine scores
            combined_score = 0.7 * cf_score / 5.0 + 0.3 * avg_cb_sim
            refined_recs.append((movie_id, combined_score, 'cascade'))
        
        # Sort by combined score
        refined_recs.sort(key=lambda x: x[1], reverse=True)
        
        return refined_recs[:n_recommendations]
    
    def get_similar_movies(self, movie_id, n=10):
        """
        Get similar movies using hybrid approach
        """
        # Get similar from CB
        cb_similar = self.cb_model.get_similar_movies(movie_id, n=n*2)
        
        # Get similar from CF (if item-based)
        if hasattr(self.cf_model, 'get_similar_movies'):
            cf_similar = self.cf_model.get_similar_movies(movie_id, n=n*2)
        else:
            cf_similar = []
        
        # Combine
        if cf_similar:
            cb_norm = self._normalize_scores(cb_similar)
            cf_norm = self._normalize_scores(cf_similar)
            
            cb_dict = {m: s for m, s in cb_norm}
            cf_dict = {m: s for m, s in cf_norm}
            
            all_movies = set(cb_dict.keys()) | set(cf_dict.keys())
            combined = []
            
            for m in all_movies:
                score = (self.cb_weight * cb_dict.get(m, 0) + 
                        self.cf_weight * cf_dict.get(m, 0))
                combined.append((m, score))
            
            combined.sort(key=lambda x: x[1], reverse=True)
            return combined[:n]
        else:
            return cb_similar[:n]
    
    def recommend_with_explanation(self, user_id, n_recommendations=10):
        """
        Generate recommendations with explanations
        """
        recommendations = self.recommend(user_id, n_recommendations)
        
        # Get user's top rated movies
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        top_rated = user_ratings.nlargest(5, 'rating')['movieId'].tolist()
        
        explained_recs = []
        for movie_id, score, source in recommendations:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id]
            
            if len(movie_info) == 0:
                continue
            
            movie_title = movie_info['title'].values[0]
            movie_genres = movie_info['genres'].values[0]
            
            # Generate explanation
            if source == 'collaborative':
                explanation = "Recommended based on users with similar taste"
            elif source == 'content-based':
                # Find most similar liked movie
                similarities = []
                for liked_id in top_rated:
                    similar = self.cb_model.get_similar_movies(liked_id, n=50)
                    for sim_movie, sim_score in similar:
                        if sim_movie == movie_id:
                            liked_title = self.movies_df[
                                self.movies_df['movieId'] == liked_id
                            ]['title'].values[0]
                            similarities.append((liked_title, sim_score))
                            break
                
                if similarities:
                    most_similar = max(similarities, key=lambda x: x[1])
                    explanation = f"Similar to '{most_similar[0]}' which you rated highly"
                else:
                    explanation = f"Matches your preferred genres: {movie_genres}"
            else:
                explanation = "Recommended based on your viewing patterns and preferences"
            
            explained_recs.append({
                'movie_id': movie_id,
                'title': movie_title,
                'genres': movie_genres,
                'score': score,
                'source': source,
                'explanation': explanation
            })
        
        return explained_recs
    
    def evaluate(self, test_df, k=10):
        """
        Evaluate the hybrid recommender
        
        Parameters:
        -----------
        test_df : pd.DataFrame
            Test set with ratings
        k : int
            Number of recommendations to evaluate
            
        Returns:
        --------
        dict : Evaluation metrics
        """
        from src.utils import evaluate_recommendations
        
        users = test_df['userId'].unique()
        
        all_predictions = []
        all_actuals = []
        hits = 0
        total_precision = 0
        total_recall = 0
        
        for user_id in users:
            # Get recommendations
            recs = self.recommend(user_id, n_recommendations=k)
            recommended_movies = set(r[0] for r in recs)
            
            # Get actual liked movies from test set
            user_test = test_df[test_df['userId'] == user_id]
            actual_liked = set(
                user_test[user_test['rating'] >= 4.0]['movieId'].tolist()
            )
            
            # Calculate metrics
            if len(actual_liked) > 0:
                hit_count = len(recommended_movies & actual_liked)
                precision = hit_count / len(recommended_movies) if len(recommended_movies) > 0 else 0
                recall = hit_count / len(actual_liked)
                
                total_precision += precision
                total_recall += recall
                
                if hit_count > 0:
                    hits += 1
        
        n_users = len(users)
        
        metrics = {
            'hit_rate': hits / n_users if n_users > 0 else 0,
            'precision@k': total_precision / n_users if n_users > 0 else 0,
            'recall@k': total_recall / n_users if n_users > 0 else 0
        }
        
        # F1 score
        if metrics['precision@k'] + metrics['recall@k'] > 0:
            metrics['f1@k'] = (2 * metrics['precision@k'] * metrics['recall@k'] / 
                              (metrics['precision@k'] + metrics['recall@k']))
        else:
            metrics['f1@k'] = 0
        
        return metrics
    
    def save_model(self, filepath=None):
        """Save hybrid model to disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'hybrid_recommender.joblib')
        
        model_data = {
            'cf_weight': self.cf_weight,
            'cb_weight': self.cb_weight,
            'use_mf': self.use_mf,
            'cf_model': self.cf_model,
            'cb_model': self.cb_model,
            'movies_df': self.movies_df,
            'ratings_df': self.ratings_df,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, filepath)
        print(f"Hybrid model saved to {filepath}")
    
    def load_model(self, filepath=None):
        """Load hybrid model from disk"""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'hybrid_recommender.joblib')
        
        model_data = joblib.load(filepath)
        
        self.cf_weight = model_data['cf_weight']
        self.cb_weight = model_data['cb_weight']
        self.use_mf = model_data['use_mf']
        self.cf_model = model_data['cf_model']
        self.cb_model = model_data['cb_model']
        self.movies_df = model_data['movies_df']
        self.ratings_df = model_data['ratings_df']
        self.is_fitted = model_data['is_fitted']
        
        print(f"Hybrid model loaded from {filepath}")
        return self


def main():
    """Test hybrid recommender"""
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
    
    # Test Hybrid Recommender
    print("\n" + "="*50)
    print("Testing Hybrid Recommender")
    print("="*50)
    
    hybrid = HybridRecommender(cf_weight=0.6, cb_weight=0.4, use_mf=True)
    hybrid.fit(movies_df, train_df)
    
    # Get recommendations
    user_id = train_df['userId'].iloc[0]
    
    print(f"\nHybrid recommendations for user {user_id}:")
    for strategy in ['weighted', 'switching', 'cascade']:
        print(f"\n  Strategy: {strategy}")
        recs = hybrid.recommend(user_id, n_recommendations=5, strategy=strategy)
        for movie_id, score, source in recs:
            title = movies_df[movies_df['movieId'] == movie_id]['title'].values[0]
            print(f"    {title}: {score:.3f} ({source})")
    
    # Get recommendations with explanations
    print("\nRecommendations with explanations:")
    explained_recs = hybrid.recommend_with_explanation(user_id, n_recommendations=3)
    for rec in explained_recs:
        print(f"\n  {rec['title']}")
        print(f"    Genres: {rec['genres']}")
        print(f"    Score: {rec['score']:.3f}")
        print(f"    Why: {rec['explanation']}")
    
    # Evaluate
    print("\nEvaluating hybrid recommender...")
    metrics = hybrid.evaluate(test_df, k=10)
    print(f"  Hit Rate: {metrics['hit_rate']:.4f}")
    print(f"  Precision@10: {metrics['precision@k']:.4f}")
    print(f"  Recall@10: {metrics['recall@k']:.4f}")
    print(f"  F1@10: {metrics['f1@k']:.4f}")


if __name__ == "__main__":
    main()
