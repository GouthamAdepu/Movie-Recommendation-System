"""
Streamlit Web Application for Movie Recommendation System
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import DataLoader, DataPreprocessor
from src.collaborative_filtering import CollaborativeFiltering, MatrixFactorization
from src.content_based_filtering import ContentBasedFiltering
from src.hybrid_recommender import HybridRecommender
from src.utils import get_movie_info, get_user_profile


# Page configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


@st.cache_resource
def load_data():
    """Load and cache data"""
    loader = DataLoader()
    try:
        movies_df, ratings_df = loader.load_data()
    except FileNotFoundError:
        movies_df, ratings_df = loader.create_sample_data(
            n_users=200, n_movies=1000, n_ratings=20000
        )
    
    preprocessor = DataPreprocessor(movies_df, ratings_df)
    movies_df, ratings_df = preprocessor.clean_data()
    preprocessor.extract_year_from_title()
    
    return movies_df, ratings_df


@st.cache_resource
def train_models(_movies_df, _ratings_df):
    """Train and cache models"""
    models = {}
    
    # Train Hybrid model
    hybrid = HybridRecommender(cf_weight=0.6, cb_weight=0.4, use_mf=True)
    hybrid.fit(_movies_df, _ratings_df)
    models['hybrid'] = hybrid
    
    # Train Content-Based model
    cb = ContentBasedFiltering(feature_type='combined')
    cb.fit(_movies_df, _ratings_df)
    models['content'] = cb
    
    return models


def main():
    # Title
    st.title("🎬 Movie Recommendation System")
    st.markdown("---")
    
    # Load data
    with st.spinner("Loading data..."):
        movies_df, ratings_df = load_data()
    
    # Train models
    with st.spinner("Training models..."):
        models = train_models(movies_df, ratings_df)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select a page:",
        ["Home", "Get Recommendations", "Find Similar Movies", 
         "Search Movies", "User Profile", "Top Movies", "About"]
    )
    
    if page == "Home":
        st.header("Welcome to the Movie Recommendation System!")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Movies", len(movies_df))
        with col2:
            st.metric("Total Ratings", len(ratings_df))
        with col3:
            st.metric("Total Users", ratings_df['userId'].nunique())
        
        st.markdown("---")
        
        st.subheader("Quick Stats")
        
        # Rating distribution
        st.write("**Rating Distribution:**")
        rating_counts = ratings_df['rating'].value_counts().sort_index()
        st.bar_chart(rating_counts)
        
        # Genre distribution
        st.write("**Top Genres:**")
        all_genres = []
        for genres in movies_df['genres'].dropna():
            all_genres.extend(genres.split('|'))
        genre_counts = pd.Series(all_genres).value_counts().head(10)
        st.bar_chart(genre_counts)
    
    elif page == "Get Recommendations":
        st.header("🎯 Personalized Recommendations")
        
        # User selection
        user_ids = sorted(ratings_df['userId'].unique())
        selected_user = st.selectbox("Select User ID:", user_ids)
        
        # Model selection
        model_choice = st.selectbox(
            "Select Recommendation Model:",
            ["Hybrid (Recommended)", "Content-Based"]
        )
        
        n_recs = st.slider("Number of Recommendations:", 5, 20, 10)
        
        if st.button("Get Recommendations"):
            with st.spinner("Generating recommendations..."):
                if "Hybrid" in model_choice:
                    model = models['hybrid']
                    recs = model.recommend(selected_user, n_recs)
                else:
                    model = models['content']
                    recs = model.recommend(selected_user, ratings_df, n_recs)
                    recs = [(m, s, 'content-based') for m, s in recs]
            
            st.subheader(f"Top {n_recs} Recommendations for User {selected_user}")
            
            # Display recommendations
            for i, (movie_id, score, source) in enumerate(recs, 1):
                movie_info = get_movie_info(movies_df, movie_id)
                if movie_info:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**{i}. {movie_info['title']}**")
                        st.write(f"Genres: {', '.join(movie_info['genres'])}")
                    with col2:
                        st.write(f"Score: {score:.3f}")
                        st.caption(f"Source: {source}")
                    st.markdown("---")
    
    elif page == "Find Similar Movies":
        st.header("🔍 Find Similar Movies")
        
        # Movie search
        search_query = st.text_input("Search for a movie:")
        
        if search_query:
            matching_movies = movies_df[
                movies_df['title'].str.lower().str.contains(
                    search_query.lower(), na=False
                )
            ].head(10)
            
            if len(matching_movies) > 0:
                selected_movie = st.selectbox(
                    "Select a movie:",
                    matching_movies['movieId'].tolist(),
                    format_func=lambda x: movies_df[
                        movies_df['movieId'] == x
                    ]['title'].values[0]
                )
                
                n_similar = st.slider("Number of similar movies:", 5, 15, 10)
                
                if st.button("Find Similar"):
                    with st.spinner("Finding similar movies..."):
                        model = models['content']
                        similar = model.get_similar_movies(selected_movie, n_similar)
                    
                    movie_title = movies_df[
                        movies_df['movieId'] == selected_movie
                    ]['title'].values[0]
                    
                    st.subheader(f"Movies similar to '{movie_title}'")
                    
                    for movie_id, sim_score in similar:
                        movie_info = get_movie_info(movies_df, movie_id)
                        if movie_info:
                            col1, col2 = st.columns([4, 1])
                            with col1:
                                st.write(f"**{movie_info['title']}**")
                                st.write(f"Genres: {', '.join(movie_info['genres'])}")
                            with col2:
                                st.progress(sim_score)
                                st.caption(f"Similarity: {sim_score:.2f}")
                            st.markdown("---")
            else:
                st.warning("No movies found matching your search.")
    
    elif page == "Search Movies":
        st.header("🔎 Movie Search")
        
        search_query = st.text_input("Enter movie title:")
        
        if search_query:
            results = movies_df[
                movies_df['title'].str.lower().str.contains(
                    search_query.lower(), na=False
                )
            ].head(20)
            
            if len(results) > 0:
                st.write(f"Found {len(results)} movies:")
                
                for _, row in results.iterrows():
                    with st.expander(f"📽️ {row['title']}"):
                        st.write(f"**Movie ID:** {row['movieId']}")
                        st.write(f"**Genres:** {row['genres']}")
                        
                        # Get movie stats
                        movie_ratings = ratings_df[
                            ratings_df['movieId'] == row['movieId']
                        ]
                        if len(movie_ratings) > 0:
                            st.write(f"**Average Rating:** {movie_ratings['rating'].mean():.2f}")
                            st.write(f"**Number of Ratings:** {len(movie_ratings)}")
            else:
                st.info("No movies found matching your search.")
    
    elif page == "User Profile":
        st.header("👤 User Profile")
        
        user_ids = sorted(ratings_df['userId'].unique())
        selected_user = st.selectbox("Select User ID:", user_ids)
        
        if st.button("View Profile"):
            profile = get_user_profile(ratings_df, movies_df, selected_user)
            
            if profile:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Ratings Given", profile['n_ratings'])
                with col2:
                    st.metric("Average Rating", f"{profile['avg_rating']:.2f}")
                with col3:
                    st.metric("Rating Std Dev", f"{profile['rating_std']:.2f}")
                
                st.subheader("Favorite Genres")
                if profile['favorite_genres']:
                    genre_df = pd.DataFrame(
                        list(profile['favorite_genres'].items()),
                        columns=['Genre', 'Count']
                    )
                    st.bar_chart(genre_df.set_index('Genre'))
                
                st.subheader("Top Rated Movies")
                for movie in profile['top_rated_movies']:
                    st.write(f"⭐ **{movie['title']}** - Rating: {movie['rating']}")
    
    elif page == "Top Movies":
        st.header("🏆 Top Movies")
        
        tab1, tab2 = st.tabs(["Top Rated", "Most Popular"])
        
        with tab1:
            min_ratings = st.slider("Minimum number of ratings:", 1, 50, 10)
            
            # Calculate top rated
            movie_stats = ratings_df.groupby('movieId').agg({
                'rating': ['mean', 'count']
            }).reset_index()
            movie_stats.columns = ['movieId', 'avg_rating', 'num_ratings']
            movie_stats = movie_stats[movie_stats['num_ratings'] >= min_ratings]
            
            top_rated = movie_stats.nlargest(20, 'avg_rating').merge(
                movies_df[['movieId', 'title', 'genres']], on='movieId'
            )
            
            for i, row in top_rated.iterrows():
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"**{row['title']}**")
                    st.caption(f"Genres: {row['genres']}")
                with col2:
                    st.write(f"⭐ {row['avg_rating']:.2f}")
                    st.caption(f"({int(row['num_ratings'])} ratings)")
                st.markdown("---")
        
        with tab2:
            movie_counts = ratings_df['movieId'].value_counts().reset_index()
            movie_counts.columns = ['movieId', 'num_ratings']
            
            popular = movie_counts.head(20).merge(
                movies_df[['movieId', 'title', 'genres']], on='movieId'
            )
            
            for i, row in popular.iterrows():
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"**{row['title']}**")
                    st.caption(f"Genres: {row['genres']}")
                with col2:
                    st.write(f"📊 {row['num_ratings']} ratings")
                st.markdown("---")
    
    elif page == "About":
        st.header("ℹ️ About")
        
        st.markdown("""
        ## Movie Recommendation System
        
        This application implements a **hybrid recommendation system** that combines:
        
        1. **Collaborative Filtering** - Recommends movies based on similar users' preferences
        2. **Content-Based Filtering** - Recommends movies similar to those you've liked
        3. **Matrix Factorization** - Uses latent factors to predict preferences
        
        ### How it works:
        
        - **User-Based CF**: Finds users with similar taste and recommends what they liked
        - **Item-Based CF**: Finds movies similar to what you've watched based on rating patterns
        - **Content-Based**: Uses movie metadata (genres, titles) to find similar content
        - **Hybrid**: Combines multiple approaches for better recommendations
        
        ### Technologies Used:
        - Python
        - Scikit-learn
        - Pandas & NumPy
        - Streamlit
        
        ### Dataset:
        This demo uses a sample dataset inspired by MovieLens.
        """)


if __name__ == "__main__":
    main()
