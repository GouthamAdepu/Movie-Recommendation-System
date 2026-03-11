"""
Configuration settings for Movie Recommendation System
"""

import os

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
LOGS_DIR = os.path.join(BASE_DIR, 'logs')

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model parameters
COLLABORATIVE_FILTERING_PARAMS = {
    'n_factors': 100,
    'n_epochs': 20,
    'lr_all': 0.005,
    'reg_all': 0.02,
    'random_state': 42
}

CONTENT_BASED_PARAMS = {
    'max_features': 5000,
    'ngram_range': (1, 2),
    'min_df': 2,
    'stop_words': 'english'
}

# Recommendation settings
DEFAULT_NUM_RECOMMENDATIONS = 10
MIN_RATINGS_FOR_USER = 5
MIN_RATINGS_FOR_MOVIE = 10

# Data settings
MOVIELENS_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
MOVIELENS_FULL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest.zip"

# Feature weights for hybrid model
HYBRID_WEIGHTS = {
    'collaborative': 0.6,
    'content_based': 0.4
}
