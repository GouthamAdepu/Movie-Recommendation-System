"""
Data Preprocessing Module for Movie Recommendation System
Handles data loading, cleaning, and feature extraction
Supports both MovieLens and Bollywood Movie datasets
"""

import os
import zipfile
import requests
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, MOVIELENS_SMALL_URL


class DataLoader:
    """Class to load and preprocess movie recommendation data"""
    
    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = data_dir
        self.movies_df = None
        self.ratings_df = None
        self.tags_df = None
        self.links_df = None
        self.actors_df = None
        self.directors_df = None
        self.dataset_type = 'movielens'
        
    def download_movielens_data(self, url=MOVIELENS_SMALL_URL):
        """Download MovieLens dataset"""
        zip_path = os.path.join(self.data_dir, 'movielens.zip')
        
        if not os.path.exists(zip_path):
            print("Downloading MovieLens dataset...")
            response = requests.get(url, stream=True)
            total_size = int(response.headers.get('content-length', 0))
            
            with open(zip_path, 'wb') as f:
                for chunk in tqdm(response.iter_content(chunk_size=8192),
                                  total=total_size//8192,
                                  desc="Downloading"):
                    f.write(chunk)
            
            print("Download complete. Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            print("Extraction complete!")
        else:
            print("Dataset already exists locally.")
    
    def load_bollywood_data(self, data_path=None):
        """Load Bollywood Movie Dataset from Kaggle"""
        if data_path is None:
            data_path = self.data_dir
        
        movie_detail_path = os.path.join(data_path, 'BollywoodMovieDetail.csv')
        actor_ranking_path = os.path.join(data_path, 'BollywoodActorRanking.csv')
        director_ranking_path = os.path.join(data_path, 'BollywoodDirectorRanking.csv')
        
        if not os.path.exists(movie_detail_path):
            raise FileNotFoundError(
                f"Bollywood dataset not found at {data_path}. "
                "Please download from: https://www.kaggle.com/datasets/mitesh58/bollywood-movie-dataset"
            )
        
        self.dataset_type = 'bollywood'
        print(f"Loading Bollywood data from: {data_path}")
        
        self.movies_df = pd.read_csv(movie_detail_path)
        print(f"Loaded {len(self.movies_df)} Bollywood movies")
        
        if os.path.exists(actor_ranking_path):
            self.actors_df = pd.read_csv(actor_ranking_path)
            print(f"Loaded {len(self.actors_df)} actor rankings")
        
        if os.path.exists(director_ranking_path):
            self.directors_df = pd.read_csv(director_ranking_path)
            print(f"Loaded {len(self.directors_df)} director rankings")
        
        self.movies_df, self.ratings_df = self._process_bollywood_data()
        
        return self.movies_df, self.ratings_df
    
    def _process_bollywood_data(self):
        """Process Bollywood data into standard format"""
        movies_processed = pd.DataFrame()
        
        if 'imdbId' in self.movies_df.columns:
            movies_processed['movieId'] = range(1, len(self.movies_df) + 1)
            movies_processed['imdbId'] = self.movies_df['imdbId']
        else:
            movies_processed['movieId'] = range(1, len(self.movies_df) + 1)
        
        if 'title' in self.movies_df.columns:
            movies_processed['title'] = self.movies_df['title'].fillna('Unknown')
        elif 'name' in self.movies_df.columns:
            movies_processed['title'] = self.movies_df['name'].fillna('Unknown')
        else:
            movies_processed['title'] = [f"Movie {i}" for i in range(1, len(self.movies_df) + 1)]
        
        if 'releaseYear' in self.movies_df.columns:
            movies_processed['year'] = pd.to_numeric(self.movies_df['releaseYear'], errors='coerce')
            movies_processed['title'] = movies_processed.apply(
                lambda x: f"{x['title']} ({int(x['year'])})" 
                if pd.notna(x['year']) and str(int(x['year'])) not in str(x['title'])
                else x['title'], axis=1
            )
        
        if 'genre' in self.movies_df.columns:
            movies_processed['genres'] = self.movies_df['genre'].fillna('Unknown')
            movies_processed['genres'] = movies_processed['genres'].str.replace(',', '|').str.replace(';', '|').str.strip()
        else:
            movies_processed['genres'] = 'Unknown'
        
        for col in ['actors1', 'actors2', 'actors3']:
            if col in self.movies_df.columns:
                movies_processed[col.replace('actors', 'actor')] = self.movies_df[col].fillna('')
        
        if 'directors' in self.movies_df.columns:
            movies_processed['director'] = self.movies_df['directors'].fillna('')
        if 'budget' in self.movies_df.columns:
            movies_processed['budget'] = self.movies_df['budget']
        if 'runtime' in self.movies_df.columns:
            movies_processed['runtime'] = self.movies_df['runtime']
        if 'hitFlop' in self.movies_df.columns:
            movies_processed['hitFlop'] = self.movies_df['hitFlop']
        
        ratings_df = self._generate_synthetic_ratings(movies_processed)
        
        return movies_processed, ratings_df
    
    def _generate_synthetic_ratings(self, movies_df, n_users=500, ratings_per_user=(20, 100)):
        """Generate synthetic user ratings based on movie hitFlop scores"""
        print("Generating synthetic user ratings based on movie success data...")
        
        np.random.seed(42)
        ratings_list = []
        
        n_movies = len(movies_df)
        movie_ids = movies_df['movieId'].tolist()
        
        if 'hitFlop' in movies_df.columns:
            hit_scores = movies_df.set_index('movieId')['hitFlop'].to_dict()
        else:
            hit_scores = {mid: np.random.randint(1, 10) for mid in movie_ids}
        
        for user_id in range(1, n_users + 1):
            n_ratings = np.random.randint(ratings_per_user[0], ratings_per_user[1])
            rated_movies = np.random.choice(movie_ids, min(n_ratings, n_movies), replace=False)
            
            for movie_id in rated_movies:
                base_hit_score = hit_scores.get(movie_id, 5)
                base_rating = (base_hit_score / 9) * 4 + 1
                noise = np.random.normal(0, 0.5)
                rating = np.clip(base_rating + noise, 0.5, 5.0)
                rating = round(rating * 2) / 2
                
                ratings_list.append({
                    'userId': user_id,
                    'movieId': movie_id,
                    'rating': rating,
                    'timestamp': np.random.randint(1000000000, 1700000000)
                })
        
        ratings_df = pd.DataFrame(ratings_list)
        print(f"Generated {len(ratings_df)} synthetic ratings from {n_users} users")
        
        return ratings_df
            
    def load_data(self, data_path=None, dataset_type='auto'):
        """Load all data files from the dataset"""
        if data_path is None:
            data_path = self.data_dir
        
        if dataset_type == 'auto':
            bollywood_path = os.path.join(data_path, 'BollywoodMovieDetail.csv')
            if os.path.exists(bollywood_path):
                dataset_type = 'bollywood'
            else:
                dataset_type = 'movielens'
        
        if dataset_type == 'bollywood':
            return self.load_bollywood_data(data_path)
        
        # For MovieLens, look for the extracted folder
        folders = [f for f in os.listdir(self.data_dir) 
                  if os.path.isdir(os.path.join(self.data_dir, f)) and 'ml-' in f]
        if folders:
            data_path = os.path.join(self.data_dir, folders[0])
        else:
            raise FileNotFoundError("No MovieLens or Bollywood data found.")
        
        print(f"Loading data from: {data_path}")
        
        movies_path = os.path.join(data_path, 'movies.csv')
        if os.path.exists(movies_path):
            self.movies_df = pd.read_csv(movies_path)
            print(f"Loaded {len(self.movies_df)} movies")
        
        ratings_path = os.path.join(data_path, 'ratings.csv')
        if os.path.exists(ratings_path):
            self.ratings_df = pd.read_csv(ratings_path)
            print(f"Loaded {len(self.ratings_df)} ratings")
        
        tags_path = os.path.join(data_path, 'tags.csv')
        if os.path.exists(tags_path):
            self.tags_df = pd.read_csv(tags_path)
            print(f"Loaded {len(self.tags_df)} tags")
        
        links_path = os.path.join(data_path, 'links.csv')
        if os.path.exists(links_path):
            self.links_df = pd.read_csv(links_path)
            print(f"Loaded {len(self.links_df)} links")
            
        return self.movies_df, self.ratings_df
    
    def create_sample_bollywood_data(self, n_users=300, n_ratings_range=(30, 150)):
        """Create sample Bollywood movie data for testing"""
        print("Creating sample Bollywood movie data...")
        
        genres_list = ['Action', 'Comedy', 'Drama', 'Romance', 'Thriller', 
                       'Crime', 'Family', 'Musical', 'Biography', 'Horror']
        
        bollywood_movies = [
            {"title": "3 Idiots", "year": 2009, "genres": "Comedy|Drama", "hitFlop": 9, "director": "Rajkumar Hirani", "actors": ["Aamir Khan", "R. Madhavan", "Sharman Joshi"]},
            {"title": "Dangal", "year": 2016, "genres": "Biography|Drama|Sport", "hitFlop": 9, "director": "Nitesh Tiwari", "actors": ["Aamir Khan", "Fatima Sana Shaikh", "Sanya Malhotra"]},
            {"title": "PK", "year": 2014, "genres": "Comedy|Drama|Sci-Fi", "hitFlop": 9, "director": "Rajkumar Hirani", "actors": ["Aamir Khan", "Anushka Sharma", "Sanjay Dutt"]},
            {"title": "Bajrangi Bhaijaan", "year": 2015, "genres": "Action|Comedy|Drama", "hitFlop": 9, "director": "Kabir Khan", "actors": ["Salman Khan", "Kareena Kapoor", "Nawazuddin Siddiqui"]},
            {"title": "Sultan", "year": 2016, "genres": "Action|Drama|Romance", "hitFlop": 8, "director": "Ali Abbas Zafar", "actors": ["Salman Khan", "Anushka Sharma"]},
            {"title": "Dilwale Dulhania Le Jayenge", "year": 1995, "genres": "Drama|Musical|Romance", "hitFlop": 9, "director": "Aditya Chopra", "actors": ["Shah Rukh Khan", "Kajol"]},
            {"title": "Kabhi Khushi Kabhie Gham", "year": 2001, "genres": "Drama|Musical|Romance", "hitFlop": 8, "director": "Karan Johar", "actors": ["Shah Rukh Khan", "Kajol", "Amitabh Bachchan"]},
            {"title": "Chennai Express", "year": 2013, "genres": "Action|Comedy|Romance", "hitFlop": 8, "director": "Rohit Shetty", "actors": ["Shah Rukh Khan", "Deepika Padukone"]},
            {"title": "Dhoom 3", "year": 2013, "genres": "Action|Crime|Thriller", "hitFlop": 8, "director": "Vijay Krishna Acharya", "actors": ["Aamir Khan", "Abhishek Bachchan", "Katrina Kaif"]},
            {"title": "Kick", "year": 2014, "genres": "Action|Comedy|Crime", "hitFlop": 7, "director": "Sajid Nadiadwala", "actors": ["Salman Khan", "Jacqueline Fernandez"]},
            {"title": "Bang Bang!", "year": 2014, "genres": "Action|Romance|Thriller", "hitFlop": 7, "director": "Siddharth Anand", "actors": ["Hrithik Roshan", "Katrina Kaif"]},
            {"title": "Yeh Jawaani Hai Deewani", "year": 2013, "genres": "Comedy|Drama|Romance", "hitFlop": 8, "director": "Ayan Mukerji", "actors": ["Ranbir Kapoor", "Deepika Padukone"]},
            {"title": "Singham", "year": 2011, "genres": "Action|Crime|Drama", "hitFlop": 7, "director": "Rohit Shetty", "actors": ["Ajay Devgn", "Kajal Aggarwal"]},
            {"title": "Golmaal 3", "year": 2010, "genres": "Action|Comedy", "hitFlop": 7, "director": "Rohit Shetty", "actors": ["Ajay Devgn", "Kareena Kapoor", "Arshad Warsi"]},
            {"title": "Ra.One", "year": 2011, "genres": "Action|Sci-Fi|Thriller", "hitFlop": 6, "director": "Anubhav Sinha", "actors": ["Shah Rukh Khan", "Kareena Kapoor"]},
            {"title": "Ek Tha Tiger", "year": 2012, "genres": "Action|Romance|Thriller", "hitFlop": 8, "director": "Kabir Khan", "actors": ["Salman Khan", "Katrina Kaif"]},
            {"title": "Jab Tak Hai Jaan", "year": 2012, "genres": "Drama|Musical|Romance", "hitFlop": 7, "director": "Yash Chopra", "actors": ["Shah Rukh Khan", "Katrina Kaif", "Anushka Sharma"]},
            {"title": "Barfi!", "year": 2012, "genres": "Comedy|Drama|Romance", "hitFlop": 8, "director": "Anurag Basu", "actors": ["Ranbir Kapoor", "Priyanka Chopra", "Ileana D'Cruz"]},
            {"title": "Agneepath", "year": 2012, "genres": "Action|Crime|Drama", "hitFlop": 7, "director": "Karan Malhotra", "actors": ["Hrithik Roshan", "Sanjay Dutt", "Priyanka Chopra"]},
            {"title": "Student of the Year", "year": 2012, "genres": "Comedy|Drama|Romance", "hitFlop": 6, "director": "Karan Johar", "actors": ["Sidharth Malhotra", "Varun Dhawan", "Alia Bhatt"]},
            {"title": "Queen", "year": 2014, "genres": "Comedy|Drama", "hitFlop": 8, "director": "Vikas Bahl", "actors": ["Kangana Ranaut", "Rajkummar Rao"]},
            {"title": "Dil Dhadakne Do", "year": 2015, "genres": "Comedy|Drama|Romance", "hitFlop": 6, "director": "Zoya Akhtar", "actors": ["Ranveer Singh", "Priyanka Chopra", "Anushka Sharma"]},
            {"title": "Prem Ratan Dhan Payo", "year": 2015, "genres": "Drama|Musical|Romance", "hitFlop": 7, "director": "Sooraj Barjatya", "actors": ["Salman Khan", "Sonam Kapoor"]},
            {"title": "Bajirao Mastani", "year": 2015, "genres": "Drama|Musical|Romance", "hitFlop": 8, "director": "Sanjay Leela Bhansali", "actors": ["Ranveer Singh", "Deepika Padukone", "Priyanka Chopra"]},
            {"title": "Dilwale", "year": 2015, "genres": "Action|Comedy|Romance", "hitFlop": 6, "director": "Rohit Shetty", "actors": ["Shah Rukh Khan", "Kajol", "Varun Dhawan"]},
            {"title": "Airlift", "year": 2016, "genres": "Drama|Thriller", "hitFlop": 7, "director": "Raja Krishna Menon", "actors": ["Akshay Kumar", "Nimrat Kaur"]},
            {"title": "Fan", "year": 2016, "genres": "Action|Drama|Thriller", "hitFlop": 5, "director": "Maneesh Sharma", "actors": ["Shah Rukh Khan"]},
            {"title": "Housefull 3", "year": 2016, "genres": "Action|Comedy", "hitFlop": 6, "director": "Sajid-Farhad", "actors": ["Akshay Kumar", "Abhishek Bachchan", "Riteish Deshmukh"]},
            {"title": "Ae Dil Hai Mushkil", "year": 2016, "genres": "Drama|Musical|Romance", "hitFlop": 7, "director": "Karan Johar", "actors": ["Ranbir Kapoor", "Anushka Sharma", "Aishwarya Rai"]},
            {"title": "M.S. Dhoni: The Untold Story", "year": 2016, "genres": "Biography|Drama|Sport", "hitFlop": 8, "director": "Neeraj Pandey", "actors": ["Sushant Singh Rajput", "Disha Patani"]},
            {"title": "Raees", "year": 2017, "genres": "Action|Crime|Thriller", "hitFlop": 7, "director": "Rahul Dholakia", "actors": ["Shah Rukh Khan", "Mahira Khan", "Nawazuddin Siddiqui"]},
            {"title": "Kaabil", "year": 2017, "genres": "Action|Romance|Thriller", "hitFlop": 6, "director": "Sanjay Gupta", "actors": ["Hrithik Roshan", "Yami Gautam"]},
            {"title": "Badrinath Ki Dulhania", "year": 2017, "genres": "Comedy|Drama|Romance", "hitFlop": 7, "director": "Shashank Khaitan", "actors": ["Varun Dhawan", "Alia Bhatt"]},
            {"title": "Toilet: Ek Prem Katha", "year": 2017, "genres": "Comedy|Drama|Romance", "hitFlop": 7, "director": "Shree Narayan Singh", "actors": ["Akshay Kumar", "Bhumi Pednekar"]},
            {"title": "Judwaa 2", "year": 2017, "genres": "Action|Comedy|Romance", "hitFlop": 7, "director": "David Dhawan", "actors": ["Varun Dhawan", "Jacqueline Fernandez", "Taapsee Pannu"]},
            {"title": "Secret Superstar", "year": 2017, "genres": "Drama|Musical", "hitFlop": 8, "director": "Advait Chandan", "actors": ["Zaira Wasim", "Aamir Khan"]},
            {"title": "Tiger Zinda Hai", "year": 2017, "genres": "Action|Thriller", "hitFlop": 8, "director": "Ali Abbas Zafar", "actors": ["Salman Khan", "Katrina Kaif"]},
            {"title": "Padmaavat", "year": 2018, "genres": "Drama|Romance", "hitFlop": 8, "director": "Sanjay Leela Bhansali", "actors": ["Deepika Padukone", "Ranveer Singh", "Shahid Kapoor"]},
            {"title": "Sanju", "year": 2018, "genres": "Biography|Drama", "hitFlop": 9, "director": "Rajkumar Hirani", "actors": ["Ranbir Kapoor", "Paresh Rawal", "Vicky Kaushal"]},
            {"title": "Raazi", "year": 2018, "genres": "Action|Drama|Thriller", "hitFlop": 8, "director": "Meghna Gulzar", "actors": ["Alia Bhatt", "Vicky Kaushal"]},
            {"title": "Stree", "year": 2018, "genres": "Comedy|Horror", "hitFlop": 8, "director": "Amar Kaushik", "actors": ["Rajkummar Rao", "Shraddha Kapoor"]},
            {"title": "Andhadhun", "year": 2018, "genres": "Crime|Thriller", "hitFlop": 8, "director": "Sriram Raghavan", "actors": ["Ayushmann Khurrana", "Tabu", "Radhika Apte"]},
            {"title": "Badhaai Ho", "year": 2018, "genres": "Comedy|Drama", "hitFlop": 8, "director": "Amit Ravindernath Sharma", "actors": ["Ayushmann Khurrana", "Sanya Malhotra", "Neena Gupta"]},
            {"title": "Simmba", "year": 2018, "genres": "Action|Comedy|Drama", "hitFlop": 8, "director": "Rohit Shetty", "actors": ["Ranveer Singh", "Sara Ali Khan"]},
            {"title": "Uri: The Surgical Strike", "year": 2019, "genres": "Action|Drama", "hitFlop": 9, "director": "Aditya Dhar", "actors": ["Vicky Kaushal", "Yami Gautam", "Paresh Rawal"]},
            {"title": "Gully Boy", "year": 2019, "genres": "Drama|Musical", "hitFlop": 8, "director": "Zoya Akhtar", "actors": ["Ranveer Singh", "Alia Bhatt"]},
            {"title": "Kabir Singh", "year": 2019, "genres": "Drama|Romance", "hitFlop": 8, "director": "Sandeep Reddy Vanga", "actors": ["Shahid Kapoor", "Kiara Advani"]},
            {"title": "Bharat", "year": 2019, "genres": "Action|Drama", "hitFlop": 6, "director": "Ali Abbas Zafar", "actors": ["Salman Khan", "Katrina Kaif"]},
            {"title": "War", "year": 2019, "genres": "Action|Thriller", "hitFlop": 8, "director": "Siddharth Anand", "actors": ["Hrithik Roshan", "Tiger Shroff", "Vaani Kapoor"]},
            {"title": "Chhichhore", "year": 2019, "genres": "Comedy|Drama|Romance", "hitFlop": 8, "director": "Nitesh Tiwari", "actors": ["Sushant Singh Rajput", "Shraddha Kapoor"]},
            {"title": "Tanhaji", "year": 2020, "genres": "Action|Drama", "hitFlop": 8, "director": "Om Raut", "actors": ["Ajay Devgn", "Saif Ali Khan", "Kajol"]},
            {"title": "Dil Bechara", "year": 2020, "genres": "Comedy|Drama|Romance", "hitFlop": 7, "director": "Mukesh Chhabra", "actors": ["Sushant Singh Rajput", "Sanjana Sanghi"]},
            {"title": "Shershaah", "year": 2021, "genres": "Action|Biography|Drama", "hitFlop": 8, "director": "Vishnuvardhan", "actors": ["Sidharth Malhotra", "Kiara Advani"]},
            {"title": "Sooryavanshi", "year": 2021, "genres": "Action|Comedy|Crime", "hitFlop": 7, "director": "Rohit Shetty", "actors": ["Akshay Kumar", "Katrina Kaif", "Ajay Devgn"]},
            {"title": "Gangubai Kathiawadi", "year": 2022, "genres": "Biography|Drama", "hitFlop": 7, "director": "Sanjay Leela Bhansali", "actors": ["Alia Bhatt", "Shantanu Maheshwari"]},
            {"title": "The Kashmir Files", "year": 2022, "genres": "Drama", "hitFlop": 8, "director": "Vivek Agnihotri", "actors": ["Anupam Kher", "Mithun Chakraborty"]},
            {"title": "Bhool Bhulaiyaa 2", "year": 2022, "genres": "Comedy|Horror", "hitFlop": 8, "director": "Anees Bazmee", "actors": ["Kartik Aaryan", "Kiara Advani", "Tabu"]},
            {"title": "Brahmastra: Part One", "year": 2022, "genres": "Action|Adventure|Fantasy", "hitFlop": 7, "director": "Ayan Mukerji", "actors": ["Ranbir Kapoor", "Alia Bhatt", "Amitabh Bachchan"]},
            {"title": "Drishyam 2", "year": 2022, "genres": "Crime|Drama|Thriller", "hitFlop": 8, "director": "Abhishek Pathak", "actors": ["Ajay Devgn", "Tabu", "Shriya Saran"]},
            {"title": "Pathaan", "year": 2023, "genres": "Action|Thriller", "hitFlop": 9, "director": "Siddharth Anand", "actors": ["Shah Rukh Khan", "Deepika Padukone", "John Abraham"]},
            {"title": "Jawan", "year": 2023, "genres": "Action|Thriller", "hitFlop": 9, "director": "Atlee", "actors": ["Shah Rukh Khan", "Nayanthara", "Vijay Sethupathi"]},
            {"title": "Gadar 2", "year": 2023, "genres": "Action|Drama", "hitFlop": 9, "director": "Anil Sharma", "actors": ["Sunny Deol", "Ameesha Patel"]},
            {"title": "Rocky Aur Rani Kii Prem Kahaani", "year": 2023, "genres": "Comedy|Drama|Romance", "hitFlop": 7, "director": "Karan Johar", "actors": ["Ranveer Singh", "Alia Bhatt", "Dharmendra"]},
            {"title": "OMG 2", "year": 2023, "genres": "Comedy|Drama", "hitFlop": 7, "director": "Amit Rai", "actors": ["Akshay Kumar", "Pankaj Tripathi", "Yami Gautam"]},
            {"title": "Animal", "year": 2023, "genres": "Action|Crime|Drama", "hitFlop": 8, "director": "Sandeep Reddy Vanga", "actors": ["Ranbir Kapoor", "Anil Kapoor", "Rashmika Mandanna"]},
            {"title": "Dunki", "year": 2023, "genres": "Comedy|Drama", "hitFlop": 7, "director": "Rajkumar Hirani", "actors": ["Shah Rukh Khan", "Taapsee Pannu"]},
            {"title": "Fighter", "year": 2024, "genres": "Action|Thriller", "hitFlop": 7, "director": "Siddharth Anand", "actors": ["Hrithik Roshan", "Deepika Padukone", "Anil Kapoor"]},
        ]
        
        additional_movies = []
        adjectives = ["Super", "Mega", "Ultimate", "Royal", "Grand", "Crazy", "Pyaar", "Dil", "Dosti", "Zindagi"]
        nouns = ["Hero", "Boss", "King", "Baadshah", "Star", "Champion", "Dhamaka", "Express", "Junction", "Masala"]
        
        for i in range(len(bollywood_movies), 500):
            year = np.random.randint(2001, 2024)
            genres = '|'.join(np.random.choice(genres_list, size=np.random.randint(1, 4), replace=False))
            hit_flop = np.random.randint(2, 9)
            
            additional_movies.append({
                "title": f"{np.random.choice(adjectives)} {np.random.choice(nouns)} {i}",
                "year": year,
                "genres": genres,
                "hitFlop": hit_flop,
                "director": f"Director {np.random.randint(1, 50)}",
                "actors": [f"Actor {np.random.randint(1, 100)}" for _ in range(3)]
            })
        
        all_movies = bollywood_movies + additional_movies
        
        movies_data = {
            'movieId': range(1, len(all_movies) + 1),
            'title': [f"{m['title']} ({m['year']})" for m in all_movies],
            'genres': [m['genres'] for m in all_movies],
            'year': [m['year'] for m in all_movies],
            'hitFlop': [m['hitFlop'] for m in all_movies],
            'director': [m['director'] for m in all_movies],
            'actor1': [m['actors'][0] if len(m['actors']) > 0 else '' for m in all_movies],
            'actor2': [m['actors'][1] if len(m['actors']) > 1 else '' for m in all_movies],
            'actor3': [m['actors'][2] if len(m['actors']) > 2 else '' for m in all_movies],
        }
        
        self.movies_df = pd.DataFrame(movies_data)
        self.ratings_df = self._generate_synthetic_ratings(self.movies_df, n_users=n_users, ratings_per_user=n_ratings_range)
        
        print(f"Created {len(self.movies_df)} sample Bollywood movies")
        print(f"Created {len(self.ratings_df)} sample ratings from {n_users} users")
        
        self.dataset_type = 'bollywood'
        
        return self.movies_df, self.ratings_df
    
    def create_sample_data(self, n_users=100, n_movies=500, n_ratings=10000):
        """Create sample data - now defaults to Bollywood data"""
        return self.create_sample_bollywood_data(n_users=n_users)


class DataPreprocessor:
    """Class for preprocessing movie and ratings data"""
    
    def __init__(self, movies_df, ratings_df):
        self.movies_df = movies_df.copy()
        self.ratings_df = ratings_df.copy()
        self.user_encoder = LabelEncoder()
        self.movie_encoder = LabelEncoder()
        self.rating_scaler = MinMaxScaler()
        
    def clean_data(self):
        """Clean the datasets"""
        self.movies_df = self.movies_df.dropna(subset=['movieId', 'title'])
        self.ratings_df = self.ratings_df.dropna()
        
        self.ratings_df = self.ratings_df.sort_values('timestamp').drop_duplicates(
            subset=['userId', 'movieId'], keep='last')
        
        movie_counts = self.ratings_df['movieId'].value_counts()
        valid_movies = movie_counts[movie_counts >= 1].index
        self.ratings_df = self.ratings_df[self.ratings_df['movieId'].isin(valid_movies)]
        
        user_counts = self.ratings_df['userId'].value_counts()
        valid_users = user_counts[user_counts >= 1].index
        self.ratings_df = self.ratings_df[self.ratings_df['userId'].isin(valid_users)]
        
        print(f"After cleaning: {len(self.ratings_df)} ratings, "
              f"{self.ratings_df['userId'].nunique()} users, "
              f"{self.ratings_df['movieId'].nunique()} movies")
        
        return self.movies_df, self.ratings_df
    
    def extract_year_from_title(self):
        """Extract release year from movie title"""
        if 'year' not in self.movies_df.columns:
            self.movies_df['year'] = self.movies_df['title'].str.extract(r'\((\d{4})\)$')
            self.movies_df['year'] = pd.to_numeric(self.movies_df['year'], errors='coerce')
        self.movies_df['clean_title'] = self.movies_df['title'].str.replace(r'\s*\(\d{4}\)$', '', regex=True)
        return self.movies_df
    
    def encode_genres(self):
        """One-hot encode movie genres"""
        genres_split = self.movies_df['genres'].str.get_dummies(sep='|')
        self.movies_df = pd.concat([self.movies_df, genres_split], axis=1)
        return self.movies_df
    
    def create_user_movie_matrix(self):
        """Create user-movie rating matrix"""
        user_movie_matrix = self.ratings_df.pivot_table(
            index='userId', columns='movieId', values='rating', fill_value=0)
        return user_movie_matrix
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split ratings data into train and test sets"""
        train_df, test_df = train_test_split(
            self.ratings_df, test_size=test_size, random_state=random_state)
        print(f"Train set: {len(train_df)} ratings")
        print(f"Test set: {len(test_df)} ratings")
        return train_df, test_df
    
    def get_statistics(self):
        """Get dataset statistics"""
        stats = {
            'n_users': self.ratings_df['userId'].nunique(),
            'n_movies': self.movies_df['movieId'].nunique(),
            'n_ratings': len(self.ratings_df),
            'avg_rating': self.ratings_df['rating'].mean(),
            'rating_std': self.ratings_df['rating'].std(),
            'sparsity': 1 - (len(self.ratings_df) / 
                           (self.ratings_df['userId'].nunique() * 
                            self.ratings_df['movieId'].nunique())),
            'ratings_per_user': self.ratings_df.groupby('userId').size().mean(),
            'ratings_per_movie': self.ratings_df.groupby('movieId').size().mean()
        }
        return stats


if __name__ == "__main__":
    loader = DataLoader()
    
    try:
        movies_df, ratings_df = loader.load_data(dataset_type='auto')
    except FileNotFoundError:
        print("Dataset not found, creating sample Bollywood data...")
        movies_df, ratings_df = loader.create_sample_bollywood_data()
    
    print("\n--- Dataset Statistics ---")
    preprocessor = DataPreprocessor(movies_df, ratings_df)
    movies_df, ratings_df = preprocessor.clean_data()
    stats = preprocessor.get_statistics()
    
    for key, value in stats.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
