"""
Flask Web Application for Movie Recommendation System
Run with: python app_flask.py
"""

from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import DataLoader, DataPreprocessor
from src.collaborative_filtering import CollaborativeFiltering, MatrixFactorization
from src.content_based_filtering import ContentBasedFiltering
from src.hybrid_recommender import HybridRecommender
from src.utils import get_movie_info, get_user_profile
from src.poster_service import get_poster_url

app = Flask(__name__)
app.secret_key = 'movie_recommendation_secret_key_2024'

# Global variables for models and data
movies_df = None
ratings_df = None
hybrid_model = None
content_model = None
is_loaded = False


def load_models():
    """Load data and train models"""
    global movies_df, ratings_df, hybrid_model, content_model, is_loaded
    
    if is_loaded:
        return
    
    print("Loading data and training models...")
    
    # Load data
    loader = DataLoader()
    try:
        movies_df, ratings_df = loader.load_data()
    except FileNotFoundError:
        movies_df, ratings_df = loader.create_sample_data(
            n_users=200, n_movies=1000, n_ratings=20000
        )
    
    # Preprocess
    preprocessor = DataPreprocessor(movies_df, ratings_df)
    movies_df, ratings_df = preprocessor.clean_data()
    preprocessor.extract_year_from_title()
    
    # Train models
    hybrid_model = HybridRecommender(cf_weight=0.6, cb_weight=0.4, use_mf=True)
    hybrid_model.fit(movies_df, ratings_df)
    
    content_model = ContentBasedFiltering(feature_type='combined')
    content_model.fit(movies_df, ratings_df)
    
    is_loaded = True
    print("Models loaded successfully!")


# Load models on startup
load_models()


@app.route('/')
def home():
    """Home page"""
    # Get statistics
    stats = {
        'total_movies': len(movies_df),
        'total_ratings': len(ratings_df),
        'total_users': ratings_df['userId'].nunique(),
        'avg_rating': round(ratings_df['rating'].mean(), 2)
    }
    
    # Get popular movies
    movie_counts = ratings_df['movieId'].value_counts().head(8)
    popular_movies = []
    for movie_id in movie_counts.index:
        movie = movies_df[movies_df['movieId'] == movie_id].iloc[0]
        avg_rating = ratings_df[ratings_df['movieId'] == movie_id]['rating'].mean()
        popular_movies.append({
            'id': int(movie_id),
            'title': movie['title'],
            'genres': movie['genres'],
            'rating': round(avg_rating, 1),
            'num_ratings': int(movie_counts[movie_id]),
            'poster_url': get_poster_url(movie['title'], movie['genres'])
        })
    
    # Get top rated movies
    movie_stats = ratings_df.groupby('movieId').agg({
        'rating': ['mean', 'count']
    }).reset_index()
    movie_stats.columns = ['movieId', 'avg_rating', 'num_ratings']
    movie_stats = movie_stats[movie_stats['num_ratings'] >= 5]
    top_rated = movie_stats.nlargest(8, 'avg_rating')
    
    top_movies = []
    for _, row in top_rated.iterrows():
        movie = movies_df[movies_df['movieId'] == row['movieId']].iloc[0]
        top_movies.append({
            'id': int(row['movieId']),
            'title': movie['title'],
            'genres': movie['genres'],
            'rating': round(row['avg_rating'], 1),
            'num_ratings': int(row['num_ratings']),
            'poster_url': get_poster_url(movie['title'], movie['genres'])
        })
    
    return render_template('index.html', 
                         stats=stats, 
                         popular_movies=popular_movies,
                         top_movies=top_movies)


@app.route('/recommendations')
def recommendations_page():
    """Recommendations page"""
    user_ids = sorted(ratings_df['userId'].unique().tolist())
    return render_template('recommendations.html', user_ids=user_ids)


@app.route('/api/recommend', methods=['POST'])
def get_recommendations():
    """API endpoint for getting recommendations"""
    data = request.json
    user_id = int(data.get('user_id', 1))
    n_recs = int(data.get('n_recommendations', 10))
    strategy = data.get('strategy', 'weighted')
    
    try:
        recs = hybrid_model.recommend(user_id, n_recommendations=n_recs, strategy=strategy)
        
        recommendations = []
        for movie_id, score, source in recs:
            movie_info = get_movie_info(movies_df, movie_id)
            if movie_info:
                # Get average rating
                movie_ratings = ratings_df[ratings_df['movieId'] == movie_id]
                avg_rating = movie_ratings['rating'].mean() if len(movie_ratings) > 0 else 0
                
                recommendations.append({
                    'id': int(movie_id),
                    'title': movie_info['title'],
                    'genres': ', '.join(movie_info['genres']),
                    'score': round(score, 3),
                    'source': source,
                    'avg_rating': round(avg_rating, 1),
                    'num_ratings': len(movie_ratings),
                    'poster_url': get_poster_url(movie_info['title'], ', '.join(movie_info['genres']))
                })
        
        return jsonify({'success': True, 'recommendations': recommendations})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/similar')
def similar_page():
    """Similar movies page"""
    return render_template('similar.html')


@app.route('/api/search', methods=['GET'])
def search_movies():
    """API endpoint for searching movies"""
    query = request.args.get('q', '').lower()
    limit = int(request.args.get('limit', 10))
    
    if not query:
        return jsonify({'results': []})
    
    matches = movies_df[
        movies_df['title'].str.lower().str.contains(query, na=False)
    ].head(limit)
    
    results = []
    for _, row in matches.iterrows():
        results.append({
            'id': int(row['movieId']),
            'title': row['title'],
            'genres': row['genres']
        })
    
    return jsonify({'results': results})


@app.route('/api/similar', methods=['POST'])
def get_similar_movies():
    """API endpoint for getting similar movies"""
    data = request.json
    movie_id = int(data.get('movie_id', 1))
    n_similar = int(data.get('n_similar', 10))
    
    try:
        similar = content_model.get_similar_movies(movie_id, n=n_similar)
        
        source_movie = movies_df[movies_df['movieId'] == movie_id].iloc[0]
        
        similar_movies = []
        for sim_movie_id, similarity in similar:
            movie_info = get_movie_info(movies_df, sim_movie_id)
            if movie_info:
                movie_ratings = ratings_df[ratings_df['movieId'] == sim_movie_id]
                avg_rating = movie_ratings['rating'].mean() if len(movie_ratings) > 0 else 0
                
                similar_movies.append({
                    'id': int(sim_movie_id),
                    'title': movie_info['title'],
                    'genres': ', '.join(movie_info['genres']),
                    'similarity': round(similarity, 3),
                    'avg_rating': round(avg_rating, 1),
                    'poster_url': get_poster_url(movie_info['title'], ', '.join(movie_info['genres']))
                })
        
        return jsonify({
            'success': True,
            'source': {
                'id': int(movie_id),
                'title': source_movie['title'],
                'genres': source_movie['genres']
            },
            'similar_movies': similar_movies
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/browse')
def browse_page():
    """Browse all movies page"""
    page = int(request.args.get('page', 1))
    per_page = 20
    genre_filter = request.args.get('genre', '')
    
    # Get all genres
    all_genres = set()
    for genres in movies_df['genres'].dropna():
        all_genres.update(genres.split('|'))
    all_genres = sorted(all_genres)
    
    # Filter movies
    filtered_movies = movies_df.copy()
    if genre_filter:
        filtered_movies = filtered_movies[
            filtered_movies['genres'].str.contains(genre_filter, na=False)
        ]
    
    # Pagination
    total_movies = len(filtered_movies)
    total_pages = (total_movies + per_page - 1) // per_page
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    
    page_movies = filtered_movies.iloc[start_idx:end_idx]
    
    movies_list = []
    for _, row in page_movies.iterrows():
        movie_ratings = ratings_df[ratings_df['movieId'] == row['movieId']]
        avg_rating = movie_ratings['rating'].mean() if len(movie_ratings) > 0 else 0
        
        movies_list.append({
            'id': int(row['movieId']),
            'title': row['title'],
            'genres': row['genres'],
            'avg_rating': round(avg_rating, 1),
            'num_ratings': len(movie_ratings),
            'poster_url': get_poster_url(row['title'], row['genres'])
        })
    
    return render_template('browse.html',
                         movies=movies_list,
                         genres=all_genres,
                         current_genre=genre_filter,
                         page=page,
                         total_pages=total_pages)


@app.route('/movie/<int:movie_id>')
def movie_detail(movie_id):
    """Movie detail page"""
    movie = movies_df[movies_df['movieId'] == movie_id]
    
    if len(movie) == 0:
        return render_template('404.html'), 404
    
    movie = movie.iloc[0]
    movie_ratings = ratings_df[ratings_df['movieId'] == movie_id]
    
    # Get similar movies
    similar = content_model.get_similar_movies(movie_id, n=6)
    similar_movies = []
    for sim_id, sim_score in similar:
        sim_movie = movies_df[movies_df['movieId'] == sim_id]
        if len(sim_movie) > 0:
            sim_movie = sim_movie.iloc[0]
            similar_movies.append({
                'id': int(sim_id),
                'title': sim_movie['title'],
                'genres': sim_movie['genres'],
                'similarity': round(sim_score, 2),
                'poster_url': get_poster_url(sim_movie['title'], sim_movie['genres'])
            })
    
    # Rating distribution
    rating_dist = movie_ratings['rating'].value_counts().sort_index().to_dict()
    
    movie_data = {
        'id': int(movie_id),
        'title': movie['title'],
        'genres': movie['genres'].split('|'),
        'avg_rating': round(movie_ratings['rating'].mean(), 1) if len(movie_ratings) > 0 else 0,
        'num_ratings': len(movie_ratings),
        'rating_distribution': rating_dist,
        'poster_url': get_poster_url(movie['title'], movie['genres'])
    }
    
    return render_template('movie_detail.html',
                         movie=movie_data,
                         similar_movies=similar_movies)


@app.route('/user/<int:user_id>')
def user_profile_page(user_id):
    """User profile page"""
    profile = get_user_profile(ratings_df, movies_df, user_id)
    
    if not profile:
        return render_template('404.html'), 404
    
    # Get user's recent ratings
    user_ratings = ratings_df[ratings_df['userId'] == user_id].sort_values(
        'timestamp', ascending=False
    ).head(10)
    
    recent_ratings = []
    for _, row in user_ratings.iterrows():
        movie = movies_df[movies_df['movieId'] == row['movieId']]
        if len(movie) > 0:
            recent_ratings.append({
                'movie_id': int(row['movieId']),
                'title': movie.iloc[0]['title'],
                'rating': row['rating']
            })
    
    return render_template('user_profile.html',
                         profile=profile,
                         recent_ratings=recent_ratings)


@app.route('/about')
def about_page():
    """About page"""
    return render_template('about.html')


@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404


if __name__ == '__main__':
    app.run(debug=True, port=5000)
