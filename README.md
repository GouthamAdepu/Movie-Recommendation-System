# 🎬 Movie Recommendation System

A comprehensive Machine Learning project implementing multiple recommendation algorithms to suggest movies to users based on their preferences and viewing history.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![ML](https://img.shields.io/badge/Machine%20Learning-Recommendation%20System-orange.svg)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Recommendation Algorithms](#recommendation-algorithms)
- [Evaluation Metrics](#evaluation-metrics)
- [Web Application](#web-application)
- [API Reference](#api-reference)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a **hybrid movie recommendation system** that combines multiple approaches to provide accurate and diverse movie suggestions. The system uses:

- **Collaborative Filtering** - Recommends based on similar users' preferences
- **Content-Based Filtering** - Recommends based on movie attributes (genres, titles)
- **Matrix Factorization** - Uses latent factors learned through SVD
- **Hybrid Approach** - Combines multiple methods for better results

## ✨ Features

- 🤖 **Multiple ML Algorithms**: Collaborative Filtering, Content-Based, Matrix Factorization, and Hybrid
- 📊 **Comprehensive Evaluation**: Hit Rate, Precision, Recall, NDCG, F1-Score
- 🔍 **Explainable Recommendations**: Understand why movies are recommended
- 🌐 **Web Interface**: Interactive Streamlit dashboard
- 📓 **Jupyter Notebook**: Step-by-step analysis and visualization
- 💾 **Model Persistence**: Save and load trained models
- 📈 **Diversity & Novelty Analysis**: Beyond accuracy metrics

## 📁 Project Structure

```
Movie Recommendation System/
│
├── data/                           # Data directory (created automatically)
│   └── [datasets will be stored here]
│
├── models/                         # Saved model files
│   └── [trained models stored here]
│
├── notebooks/
│   └── movie_recommendation_analysis.ipynb   # Jupyter analysis notebook
│
├── src/
│   ├── __init__.py                 # Package initialization
│   ├── data_preprocessing.py       # Data loading and preprocessing
│   ├── collaborative_filtering.py  # CF algorithms (User/Item-based, MF)
│   ├── content_based_filtering.py  # Content-based recommendation
│   ├── hybrid_recommender.py       # Hybrid recommendation system
│   └── utils.py                    # Utility functions and evaluation
│
├── app.py                          # Streamlit web application
├── main.py                         # Command-line interface
├── config.py                       # Configuration settings
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd "Movie Recommendation System"
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### Quick Demo

Run a quick demonstration of the recommendation system:

```bash
python main.py --mode demo
```

### Interactive Mode

Launch an interactive command-line interface:

```bash
python main.py --mode interactive
```

### Model Evaluation

Evaluate all recommendation models:

```bash
python main.py --mode evaluate
```

### Train and Save Models

```bash
python main.py --mode train --model hybrid
```

### Download Real Data

Download the MovieLens dataset:

```bash
python main.py --mode train --download
```

### Web Application

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

The web app will open in your browser at `http://localhost:8501`

### Jupyter Notebook

Open the analysis notebook:

```bash
jupyter notebook notebooks/movie_recommendation_analysis.ipynb
```

## 🧠 Recommendation Algorithms

### 1. Item-Based Collaborative Filtering

Recommends movies similar to those a user has liked, based on rating patterns from all users.

```python
from src.collaborative_filtering import CollaborativeFiltering

cf = CollaborativeFiltering(method='item_based', n_neighbors=20)
cf.fit(ratings_df)
recommendations = cf.recommend(user_id=1, n_recommendations=10)
```

### 2. User-Based Collaborative Filtering

Recommends movies liked by users with similar preferences.

```python
cf = CollaborativeFiltering(method='user_based', n_neighbors=20)
cf.fit(ratings_df)
recommendations = cf.recommend(user_id=1, n_recommendations=10)
```

### 3. Matrix Factorization (SVD)

Uses Singular Value Decomposition to learn latent factors for users and movies.

```python
from src.collaborative_filtering import MatrixFactorization

mf = MatrixFactorization(n_factors=50, n_epochs=20)
mf.fit(ratings_df)
recommendations = mf.recommend(user_id=1, n_recommendations=10)
```

### 4. Content-Based Filtering

Recommends movies with similar content (genres, titles) to those a user has enjoyed.

```python
from src.content_based_filtering import ContentBasedFiltering

cb = ContentBasedFiltering(feature_type='combined')
cb.fit(movies_df, ratings_df)
recommendations = cb.recommend(user_id=1, ratings_df, n_recommendations=10)
```

### 5. Hybrid Recommender

Combines collaborative and content-based approaches using various strategies.

```python
from src.hybrid_recommender import HybridRecommender

hybrid = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
hybrid.fit(movies_df, ratings_df)

# Different strategies available
recommendations = hybrid.recommend(user_id=1, strategy='weighted')   # Default
recommendations = hybrid.recommend(user_id=1, strategy='switching')  # Switch based on data
recommendations = hybrid.recommend(user_id=1, strategy='cascade')    # CF then CB refinement
```

## 📊 Evaluation Metrics

The system evaluates models using several metrics:

| Metric | Description |
|--------|-------------|
| **Hit Rate** | Proportion of users who received at least one relevant recommendation |
| **Precision@K** | Proportion of recommended items that are relevant |
| **Recall@K** | Proportion of relevant items that were recommended |
| **F1@K** | Harmonic mean of Precision and Recall |
| **NDCG@K** | Normalized Discounted Cumulative Gain (ranking quality) |
| **Diversity** | Genre coverage of recommendations |
| **Novelty** | How uncommon/surprising the recommendations are |

```python
# Evaluate the hybrid model
metrics = hybrid.evaluate(test_df, k=10)
print(f"Hit Rate: {metrics['hit_rate']:.4f}")
print(f"Precision@10: {metrics['precision@k']:.4f}")
print(f"Recall@10: {metrics['recall@k']:.4f}")
```

## 🌐 Web Application

The Streamlit web app provides:

- **Home**: Dataset overview and statistics
- **Get Recommendations**: Personalized movie suggestions
- **Find Similar Movies**: Content-based movie similarity
- **Search Movies**: Search the movie catalog
- **User Profile**: View user preferences and history
- **Top Movies**: Browse highest-rated and most popular movies

![Web App Screenshot](docs/screenshot.png)

## 📚 API Reference

### DataLoader

```python
loader = DataLoader(data_dir='./data')
loader.download_movielens_data()  # Download MovieLens dataset
movies_df, ratings_df = loader.load_data()  # Load from files
movies_df, ratings_df = loader.create_sample_data()  # Create sample data
```

### DataPreprocessor

```python
preprocessor = DataPreprocessor(movies_df, ratings_df)
movies_df, ratings_df = preprocessor.clean_data()
preprocessor.extract_year_from_title()
preprocessor.encode_genres()
train_df, test_df = preprocessor.split_data(test_size=0.2)
```

### CollaborativeFiltering

```python
cf = CollaborativeFiltering(
    method='item_based',  # or 'user_based'
    n_neighbors=20,
    metric='cosine'
)
cf.fit(ratings_df)
recommendations = cf.recommend(user_id, n_recommendations=10)
similar_movies = cf.get_similar_movies(movie_id, n=10)
```

### ContentBasedFiltering

```python
cb = ContentBasedFiltering(feature_type='combined')  # 'genres', 'text', or 'combined'
cb.fit(movies_df, ratings_df)
recommendations = cb.recommend(user_id, ratings_df, n_recommendations=10)
similar_movies = cb.get_similar_movies(movie_id, n=10)
genre_recs = cb.get_genre_recommendations(['Action', 'Sci-Fi'])
```

### HybridRecommender

```python
hybrid = HybridRecommender(
    cf_weight=0.6,
    cb_weight=0.4,
    use_mf=True  # Use Matrix Factorization for CF
)
hybrid.fit(movies_df, ratings_df)
recommendations = hybrid.recommend(user_id, n_recommendations=10, strategy='weighted')
explained_recs = hybrid.recommend_with_explanation(user_id)
metrics = hybrid.evaluate(test_df, k=10)
```

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Model parameters
COLLABORATIVE_FILTERING_PARAMS = {
    'n_factors': 100,
    'n_epochs': 20,
    'lr_all': 0.005,
    'reg_all': 0.02
}

# Recommendation settings
DEFAULT_NUM_RECOMMENDATIONS = 10

# Hybrid weights
HYBRID_WEIGHTS = {
    'collaborative': 0.6,
    'content_based': 0.4
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [MovieLens](https://grouplens.org/datasets/movielens/) for the dataset
- [Scikit-learn](https://scikit-learn.org/) for ML algorithms
- [Streamlit](https://streamlit.io/) for the web framework

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

Made with ❤️ for Movie Enthusiasts
