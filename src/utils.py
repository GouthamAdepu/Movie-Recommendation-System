"""
Utility Functions for Movie Recommendation System
Includes evaluation metrics, visualization, and helper functions
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def evaluate_recommendations(predictions, actuals, k=10):
    """
    Evaluate recommendation quality
    
    Parameters:
    -----------
    predictions : list
        List of (user_id, recommended_items) tuples
    actuals : dict
        Dictionary mapping user_id to list of actual relevant items
    k : int
        Number of recommendations to evaluate
        
    Returns:
    --------
    dict : Dictionary of evaluation metrics
    """
    precision_sum = 0
    recall_sum = 0
    ndcg_sum = 0
    hit_sum = 0
    n_users = 0
    
    for user_id, recommended in predictions:
        if user_id not in actuals:
            continue
        
        actual_items = set(actuals[user_id])
        recommended_items = recommended[:k]
        
        if len(actual_items) == 0:
            continue
        
        n_users += 1
        
        # Precision@K
        hits = sum(1 for item in recommended_items if item in actual_items)
        precision = hits / k if k > 0 else 0
        precision_sum += precision
        
        # Recall@K
        recall = hits / len(actual_items)
        recall_sum += recall
        
        # Hit Rate
        if hits > 0:
            hit_sum += 1
        
        # NDCG@K
        dcg = 0
        for i, item in enumerate(recommended_items):
            if item in actual_items:
                dcg += 1 / np.log2(i + 2)  # Position is 1-indexed
        
        # Ideal DCG
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(actual_items), k)))
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_sum += ndcg
    
    metrics = {
        'precision@k': precision_sum / n_users if n_users > 0 else 0,
        'recall@k': recall_sum / n_users if n_users > 0 else 0,
        'ndcg@k': ndcg_sum / n_users if n_users > 0 else 0,
        'hit_rate': hit_sum / n_users if n_users > 0 else 0,
        'n_users': n_users
    }
    
    # F1 Score
    if metrics['precision@k'] + metrics['recall@k'] > 0:
        metrics['f1@k'] = (2 * metrics['precision@k'] * metrics['recall@k'] / 
                         (metrics['precision@k'] + metrics['recall@k']))
    else:
        metrics['f1@k'] = 0
    
    return metrics


def calculate_rmse(predictions, actuals):
    """
    Calculate Root Mean Squared Error
    
    Parameters:
    -----------
    predictions : array-like
        Predicted ratings
    actuals : array-like
        Actual ratings
        
    Returns:
    --------
    float : RMSE value
    """
    return np.sqrt(mean_squared_error(actuals, predictions))


def calculate_mae(predictions, actuals):
    """
    Calculate Mean Absolute Error
    
    Parameters:
    -----------
    predictions : array-like
        Predicted ratings
    actuals : array-like
        Actual ratings
        
    Returns:
    --------
    float : MAE value
    """
    return mean_absolute_error(actuals, predictions)


def get_movie_info(movies_df, movie_id):
    """
    Get detailed information about a movie
    
    Parameters:
    -----------
    movies_df : pd.DataFrame
        Movies DataFrame
    movie_id : int
        Movie ID
        
    Returns:
    --------
    dict : Movie information
    """
    movie = movies_df[movies_df['movieId'] == movie_id]
    
    if len(movie) == 0:
        return None
    
    info = {
        'movieId': movie_id,
        'title': movie['title'].values[0],
        'genres': movie['genres'].values[0].split('|')
    }
    
    if 'year' in movie.columns:
        info['year'] = movie['year'].values[0]
    
    if 'avg_rating' in movie.columns:
        info['avg_rating'] = movie['avg_rating'].values[0]
    
    if 'num_ratings' in movie.columns:
        info['num_ratings'] = movie['num_ratings'].values[0]
    
    return info


def get_user_profile(ratings_df, movies_df, user_id):
    """
    Get user's rating profile
    
    Parameters:
    -----------
    ratings_df : pd.DataFrame
        Ratings DataFrame
    movies_df : pd.DataFrame
        Movies DataFrame
    user_id : int
        User ID
        
    Returns:
    --------
    dict : User profile information
    """
    user_ratings = ratings_df[ratings_df['userId'] == user_id]
    
    if len(user_ratings) == 0:
        return None
    
    # Merge with movies
    user_data = user_ratings.merge(movies_df, on='movieId')
    
    # Calculate statistics
    profile = {
        'user_id': user_id,
        'n_ratings': len(user_ratings),
        'avg_rating': user_ratings['rating'].mean(),
        'rating_std': user_ratings['rating'].std(),
        'min_rating': user_ratings['rating'].min(),
        'max_rating': user_ratings['rating'].max()
    }
    
    # Genre preferences
    all_genres = []
    for genres in user_data['genres']:
        all_genres.extend(genres.split('|'))
    
    genre_counts = pd.Series(all_genres).value_counts()
    profile['favorite_genres'] = genre_counts.head(5).to_dict()
    
    # Top rated movies
    top_rated = user_data.nlargest(5, 'rating')[['title', 'rating', 'genres']]
    profile['top_rated_movies'] = top_rated.to_dict('records')
    
    return profile


def plot_rating_distribution(ratings_df, title="Rating Distribution"):
    """
    Plot rating distribution
    
    Parameters:
    -----------
    ratings_df : pd.DataFrame
        Ratings DataFrame
    title : str
        Plot title
    """
    plt.figure(figsize=(10, 6))
    
    # Count ratings
    rating_counts = ratings_df['rating'].value_counts().sort_index()
    
    plt.bar(rating_counts.index, rating_counts.values, color='steelblue', alpha=0.7)
    plt.xlabel('Rating', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title(title, fontsize=14)
    plt.xticks(rating_counts.index)
    
    # Add mean line
    mean_rating = ratings_df['rating'].mean()
    plt.axvline(mean_rating, color='red', linestyle='--', 
                label=f'Mean: {mean_rating:.2f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('rating_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_genre_popularity(movies_df, ratings_df=None, title="Genre Popularity"):
    """
    Plot genre popularity
    
    Parameters:
    -----------
    movies_df : pd.DataFrame
        Movies DataFrame
    ratings_df : pd.DataFrame (optional)
        Ratings DataFrame for weighted popularity
    title : str
        Plot title
    """
    plt.figure(figsize=(12, 6))
    
    # Count genres
    all_genres = []
    for genres in movies_df['genres']:
        if pd.notna(genres):
            all_genres.extend(genres.split('|'))
    
    genre_counts = pd.Series(all_genres).value_counts()
    
    # Plot
    colors = sns.color_palette("husl", len(genre_counts))
    plt.barh(genre_counts.index, genre_counts.values, color=colors)
    plt.xlabel('Number of Movies', fontsize=12)
    plt.ylabel('Genre', fontsize=12)
    plt.title(title, fontsize=14)
    
    plt.tight_layout()
    plt.savefig('genre_popularity.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_user_activity(ratings_df, n_users=50, title="User Activity"):
    """
    Plot user activity distribution
    
    Parameters:
    -----------
    ratings_df : pd.DataFrame
        Ratings DataFrame
    n_users : int
        Number of top users to show
    title : str
        Plot title
    """
    plt.figure(figsize=(14, 6))
    
    # Count ratings per user
    user_activity = ratings_df.groupby('userId').size().sort_values(ascending=False)
    
    # Plot top N users
    top_users = user_activity.head(n_users)
    
    plt.subplot(1, 2, 1)
    plt.bar(range(len(top_users)), top_users.values, color='coral')
    plt.xlabel('User Rank', fontsize=12)
    plt.ylabel('Number of Ratings', fontsize=12)
    plt.title(f'Top {n_users} Most Active Users', fontsize=12)
    
    # Distribution of ratings per user
    plt.subplot(1, 2, 2)
    plt.hist(user_activity.values, bins=50, color='steelblue', alpha=0.7)
    plt.xlabel('Number of Ratings', fontsize=12)
    plt.ylabel('Number of Users', fontsize=12)
    plt.title('Distribution of Ratings per User', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('user_activity.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_recommendation_comparison(models_metrics, title="Model Comparison"):
    """
    Compare recommendation models
    
    Parameters:
    -----------
    models_metrics : dict
        Dictionary mapping model names to their metrics
    title : str
        Plot title
    """
    plt.figure(figsize=(12, 6))
    
    metrics_to_plot = ['precision@k', 'recall@k', 'f1@k', 'ndcg@k', 'hit_rate']
    
    x = np.arange(len(metrics_to_plot))
    width = 0.8 / len(models_metrics)
    
    for i, (model_name, metrics) in enumerate(models_metrics.items()):
        values = [metrics.get(m, 0) for m in metrics_to_plot]
        plt.bar(x + i * width, values, width, label=model_name)
    
    plt.xlabel('Metric', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title(title, fontsize=14)
    plt.xticks(x + width * (len(models_metrics) - 1) / 2, 
               [m.replace('@k', '@10') for m in metrics_to_plot])
    plt.legend()
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def create_recommendation_report(recommendations, movies_df, user_profile=None):
    """
    Create a formatted recommendation report
    
    Parameters:
    -----------
    recommendations : list
        List of (movie_id, score, source) or dict with explanation
    movies_df : pd.DataFrame
        Movies DataFrame
    user_profile : dict (optional)
        User profile information
        
    Returns:
    --------
    str : Formatted report
    """
    report = []
    report.append("=" * 60)
    report.append("MOVIE RECOMMENDATION REPORT")
    report.append("=" * 60)
    
    if user_profile:
        report.append(f"\nUser Profile:")
        report.append(f"  - User ID: {user_profile.get('user_id', 'N/A')}")
        report.append(f"  - Number of Ratings: {user_profile.get('n_ratings', 'N/A')}")
        report.append(f"  - Average Rating: {user_profile.get('avg_rating', 'N/A'):.2f}")
        report.append(f"  - Favorite Genres: {', '.join(user_profile.get('favorite_genres', {}).keys())}")
    
    report.append("\n" + "-" * 60)
    report.append("TOP RECOMMENDATIONS:")
    report.append("-" * 60)
    
    for i, rec in enumerate(recommendations, 1):
        if isinstance(rec, dict):
            title = rec.get('title', 'Unknown')
            genres = rec.get('genres', 'N/A')
            score = rec.get('score', 0)
            explanation = rec.get('explanation', '')
            
            report.append(f"\n{i}. {title}")
            report.append(f"   Genres: {genres}")
            report.append(f"   Score: {score:.3f}")
            if explanation:
                report.append(f"   Why: {explanation}")
        else:
            movie_id, score, source = rec
            movie_info = get_movie_info(movies_df, movie_id)
            
            if movie_info:
                report.append(f"\n{i}. {movie_info['title']}")
                report.append(f"   Genres: {', '.join(movie_info['genres'])}")
                report.append(f"   Score: {score:.3f}")
                report.append(f"   Source: {source}")
    
    report.append("\n" + "=" * 60)
    
    return "\n".join(report)


def diversity_score(recommendations, movies_df):
    """
    Calculate diversity of recommendations based on genre coverage
    
    Parameters:
    -----------
    recommendations : list
        List of movie_ids or (movie_id, score) tuples
    movies_df : pd.DataFrame
        Movies DataFrame
        
    Returns:
    --------
    float : Diversity score (0 to 1)
    """
    if len(recommendations) == 0:
        return 0
    
    # Get movie IDs
    if isinstance(recommendations[0], tuple):
        movie_ids = [r[0] for r in recommendations]
    else:
        movie_ids = recommendations
    
    # Collect all genres
    all_genres = set()
    rec_genres = set()
    
    for genres in movies_df['genres'].dropna():
        all_genres.update(genres.split('|'))
    
    for movie_id in movie_ids:
        movie = movies_df[movies_df['movieId'] == movie_id]
        if len(movie) > 0:
            genres = movie['genres'].values[0]
            if pd.notna(genres):
                rec_genres.update(genres.split('|'))
    
    # Diversity = proportion of genres covered
    if len(all_genres) == 0:
        return 0
    
    return len(rec_genres) / len(all_genres)


def novelty_score(recommendations, ratings_df, movies_df):
    """
    Calculate novelty of recommendations (recommending less popular items)
    
    Parameters:
    -----------
    recommendations : list
        List of movie_ids or (movie_id, score) tuples
    ratings_df : pd.DataFrame
        Ratings DataFrame
    movies_df : pd.DataFrame
        Movies DataFrame
        
    Returns:
    --------
    float : Novelty score
    """
    if len(recommendations) == 0:
        return 0
    
    # Get movie IDs
    if isinstance(recommendations[0], tuple):
        movie_ids = [r[0] for r in recommendations]
    else:
        movie_ids = recommendations
    
    # Calculate popularity (number of ratings) for each movie
    movie_popularity = ratings_df['movieId'].value_counts()
    total_users = ratings_df['userId'].nunique()
    
    # Novelty = average self-information of recommended items
    novelty_sum = 0
    count = 0
    
    for movie_id in movie_ids:
        if movie_id in movie_popularity:
            popularity = movie_popularity[movie_id] / total_users
            if popularity > 0:
                novelty_sum += -np.log2(popularity)
                count += 1
    
    return novelty_sum / count if count > 0 else 0


def coverage_score(recommendations_all_users, movies_df):
    """
    Calculate catalog coverage
    
    Parameters:
    -----------
    recommendations_all_users : list of lists
        Recommendations for all users
    movies_df : pd.DataFrame
        Movies DataFrame
        
    Returns:
    --------
    float : Coverage score (0 to 1)
    """
    all_recommended = set()
    
    for user_recs in recommendations_all_users:
        if isinstance(user_recs[0], tuple):
            movie_ids = [r[0] for r in user_recs]
        else:
            movie_ids = user_recs
        all_recommended.update(movie_ids)
    
    total_movies = len(movies_df)
    
    return len(all_recommended) / total_movies if total_movies > 0 else 0


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Create sample data
    from data_preprocessing import DataLoader
    
    loader = DataLoader()
    movies_df, ratings_df = loader.create_sample_data()
    
    # Test get_movie_info
    movie_info = get_movie_info(movies_df, 1)
    print(f"\nMovie Info: {movie_info}")
    
    # Test get_user_profile
    user_profile = get_user_profile(ratings_df, movies_df, 1)
    print(f"\nUser Profile: {user_profile}")
    
    print("\nUtility functions working correctly!")
