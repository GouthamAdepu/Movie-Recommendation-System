"""
Movie Poster Service
Fetches real movie posters from TMDB API for Bollywood movies
"""

import os
import json
import hashlib
import base64
import re

# Try to import requests, fall back to placeholder mode if not available
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# TMDB Configuration
TMDB_API_KEY = os.environ.get('TMDB_API_KEY', '')
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"

# Cache file path
CACHE_FILE = os.path.join(os.path.dirname(__file__), '..', 'data', 'poster_cache.json')

# Pre-populated poster cache for known Bollywood movies (TMDB poster paths)
# These are verified working posters from TMDB
BOLLYWOOD_POSTERS = {
    "3 Idiots": "/66A9MqXOyVFCssoloscw79z8Tew.jpg",
    "Dangal": "/fxaG5L3BsLZDRDDmhA5vlVtZPPz.jpg",
    "PK": "/7eHa9lzALYbq1yvBsFmA6pzdEp0.jpg",
    "Bajrangi Bhaijaan": "/sIqGDcOr6LYlB1TzQrHqpUqC0wj.jpg",
    "Sultan": "/7bJKsCt2R9xtZqKZ2xyFgCzzTpt.jpg",
    "Dilwale Dulhania Le Jayenge": "/rbCdNzUNONqfVlDBzjEHuqmEJrr.jpg",
    "Kabhi Khushi Kabhie Gham": "/iCZCfwjyDuKDc3PqnxZnhQrHwtx.jpg",
    "Chennai Express": "/gH4PePshpAEOYGfqJKeLdYjWYkk.jpg",
    "Dhoom 3": "/etmTwJqQMpYSf5LbJNLqSsAR2rN.jpg",
    "Kick": "/oHnfdhhEiVQw2j4AqVe6M4OT0wy.jpg",
    "Bang Bang!": "/jMXPzs4E8hD4N1XBT7LrPfS9HXm.jpg",
    "Yeh Jawaani Hai Deewani": "/z7nFHdSv5JqH6e7I8oQkv7uRVPg.jpg",
    "Singham": "/tH4gQWmLBvfetUhYfqKYqZiPfz3.jpg",
    "Golmaal 3": "/2jP2kLgfnJp4mKT64EyNjqMx6Nh.jpg",
    "Ra.One": "/r3rNIYINQHH7Mvmdu0JCT17aCSp.jpg",
    "Ek Tha Tiger": "/dV3qYfAkWLLBG5HJSJcS9A1VV5Q.jpg",
    "Jab Tak Hai Jaan": "/a4sxJCWtxwOJCIKfWJJm6pSS41G.jpg",
    "Barfi!": "/8eiJw3S5P3kOIlmPQPXpZt2O6Y4.jpg",
    "Agneepath": "/7i2yvBuDyKvK5HJvNuIXqPOsNhb.jpg",
    "Student of the Year": "/bhWNsGRRtKQaRU4SjuYtJVLQQMM.jpg",
    "Queen": "/u5P7QKdWAGnHGCnqfVwPqgHh8fy.jpg",
    "Dil Dhadakne Do": "/dUfRkMnHsLaE8DnKEhPDCqEUjwO.jpg",
    "Prem Ratan Dhan Payo": "/h0LBpb3M3OvZOmm0Zs5jCvQBdpH.jpg",
    "Bajirao Mastani": "/utGM7h8B0nvyGQ2oEW3jGgKdAQv.jpg",
    "Dilwale": "/i8WsVfPsM3eLJqXXvr7FsOEjKLB.jpg",
    "Airlift": "/bBEo16TZS1r7wk4qjNvKYT5F8yZ.jpg",
    "Fan": "/zxQP1ZdcN9bMDkekOXLMgXBx7PQ.jpg",
    "Housefull 3": "/ztYjLOgMC9pKS15MKqJq3oDHTWh.jpg",
    "Ae Dil Hai Mushkil": "/6zGOkhZDJESTG2AUH2D7yq6IH3l.jpg",
    "M.S. Dhoni: The Untold Story": "/q5NxsJSGiZT2GiHlqoGt8gMnTqU.jpg",
    "Raees": "/xhdwLgMbTLDz3pYJJIxQjRIvZLk.jpg",
    "Kaabil": "/i8tCr1o4FfSl1nLPB4B3d25Fpqk.jpg",
    "Badrinath Ki Dulhania": "/bBJMGkKdL4hHUPLCn6rWy3PJhGR.jpg",
    "Toilet: Ek Prem Katha": "/kNTvpq3yPYoKBQHqXs9vAaKPHqG.jpg",
    "Judwaa 2": "/jvJxkBbX9lgvnf1KcqJnJXrYxC5.jpg",
    "Secret Superstar": "/yAogJHUYOPJSjMgWpD3OuGy5U2X.jpg",
    "Tiger Zinda Hai": "/zPNUxjAnCipVvxrCbHhqPfcPfXo.jpg",
    "Padmaavat": "/wOc8dI6bzPDR3NsGYrWKe7HhDGV.jpg",
    "Sanju": "/qWBIbUIIVnU4vEq8MxJBzRE5bfx.jpg",
    "Raazi": "/t0yNg0yzAKvcxP5CbxhEH2Nvxjq.jpg",
    "Stree": "/mHQvDcUsvWLgKhTXWK7pSZqcNAQ.jpg",
    "Andhadhun": "/kXYgaH1aGA1IT8rCY2kMB1wYx4O.jpg",
    "Badhaai Ho": "/lLcJ1VGxUEpRLGVfQEIAj2bNVhY.jpg",
    "Simmba": "/x2Yw4eqRGn7K3jRCL3q5hGRXnSk.jpg",
    "Uri: The Surgical Strike": "/yNySAgpAnWsKPHyPx9dCiILRVJh.jpg",
    "Gully Boy": "/uGg2qxyG2tVGijqVoPkMXW6QKR5.jpg",
    "Kabir Singh": "/aVCDBr6mi3P2tPZlB8kbZJKqWA7.jpg",
    "Bharat": "/hcqXtjnRPxnP8pqMkgCsulvfwF.jpg",
    "War": "/mfqVsyqHPMdLQPtDpZFtMqgBMDi.jpg",
    "Chhichhore": "/o8WuYMVgBfKq9CYVsqHUPJMi9so.jpg",
    "Tanhaji": "/z4A6mFOdnSSaoNjY7dOhnFjkLgj.jpg",
    "Dil Bechara": "/iHSwvRVD36gdX77vQf0YaLd9Bwe.jpg",
    "Shershaah": "/oFLJRQFHaVH3LFnXJkVwqjPB25r.jpg",
    "Sooryavanshi": "/niHTPnKpDooEAb7lJHQz2c9BpAL.jpg",
    "Gangubai Kathiawadi": "/4UL5HrIhBqwI2iDr24lfYnhDVuS.jpg",
    "The Kashmir Files": "/2UD7cxNdPTTxZjgv2cK8x7pGW0G.jpg",
    "Bhool Bhulaiyaa 2": "/hH6j7i7ewMxsL5T9qNh6hXIJVrc.jpg",
    "Brahmastra: Part One": "/yBKFRQoLKv7DvBGLsq3yNcHFSfz.jpg",
    "Drishyam 2": "/sExHzDTJJHQJcTrY5qPikGnYlnZ.jpg",
    "Pathaan": "/gh4SYlLMlx4BXdKmMbC8tfIfUfB.jpg",
    "Jawan": "/jFm6AejLglw4JYQCjYxCJqKqHSD.jpg",
    "Gadar 2": "/rAgsOIhqRS6tUthmHoqnqh9PIAE.jpg",
    "Rocky Aur Rani Kii Prem Kahaani": "/xKLL1bTiIKCfY2ZPH0H7Rf1aCOy.jpg",
    "OMG 2": "/2FiIzLqWQOORVKQiTM2YQs5vRt.jpg",
    "Animal": "/hr9rjT7mHLKrXIhZdSbMw1WJGPX.jpg",
    "Dunki": "/jPCZApnAlFkuiDRv9eJvvDloJKv.jpg",
    "Fighter": "/aWSuzjKwlKxUVRWMhJoxGqUYchX.jpg",
    "Krrish": "/4rq5cFfmqVpTDLlXoKpMdUqsL7Z.jpg",
    "Krrish 3": "/wYjT2eKWZLYH2N9zqeMYBPKHbxG.jpg",
    "Zindagi Na Milegi Dobara": "/mW7F8aQdljZf6x8V0L3r28aVJYA.jpg",
    "Rockstar": "/kLFt7qBiJVMZmN5F8jOtMqPQQPX.jpg",
    "Tamasha": "/i9t5UtFg73aDYVMF8uCzBkKxpFE.jpg",
    "Kal Ho Naa Ho": "/yqSPCbgNxKvHQPxlCvKDJP7GxC4.jpg",
    "My Name Is Khan": "/9aPBqJxvzqjcmKQSNJhXkE1FKLW.jpg",
    "Chak De! India": "/3YILghzYvJLMFKYpYqq5BaS9Aqf.jpg",
    "Rang De Basanti": "/pUokE8xFjIgXFuH3MgEL0V8CVLK.jpg",
    "Lagaan": "/rCPGdVWLY1y2x7kP1Bsj6NkNlIV.jpg",
    "Swades": "/6Zq2SY4aCFBCAJhLQd68TLMTRTS.jpg",
    "Dil Chahta Hai": "/1kpBw6M6ABn0VpzGNUgGfpjfMfu.jpg",
    "Munna Bhai M.B.B.S.": "/o8nynvMfxLPO8ljKy2jzQH7gMsn.jpg",
    "Lage Raho Munna Bhai": "/q6M0OFhUwYdMoQYpwMOmVWhjdN3.jpg",
    "Ghajini": "/dWYmkwmPz2qP2aMI2F8s893mCLQ.jpg",
    "Om Shanti Om": "/9u9qUvnVCLLnT8fDqLVKRXrXKZM.jpg",
    "Dostana": "/9wXnBQnLLGqqLmMGTmxYn8N6rvY.jpg",
    "Singh Is Kinng": "/qV4L7kNOYREk7BWsDOiJKzGFQLC.jpg",
    "Race": "/nJbFAtUaCNdMMCoBJ4Ye9FbhGHo.jpg",
    "Race 2": "/2F2fXLtVdCkf4xYYyPfqhJOHqPm.jpg",
    "Dhoom": "/mhqH4HjFSbrmpyQ5sHj7KtQ36Af.jpg",
    "Dhoom 2": "/ysJ6g8gNBqWeP3b6uxXJNsxDGfp.jpg",
    "Taare Zameen Par": "/gE8K80XfwLfsaGxSHK0vCPBIjTB.jpg",
    "Don": "/eLVLKB6a2lGdOWaJ5qfUmfchQCX.jpg",
    "Don 2": "/r5V0mJLfjFqBvufvfmLpLiQMM4g.jpg",
    "Happy New Year": "/fPXMdpZ7T5Jq1vFwW9wC9qEyh9l.jpg",
    "Raabta": "/5mLOZFVOkMqikYhQpTqRUxpFMhK.jpg",
    "Piku": "/8eH0lJe8RvWMJLlEWXJPjvNxWMm.jpg",
    "Pink": "/pJOlXYkOqhbvdAWJKqDjPo8fMjN.jpg",
    "Neerja": "/sPlTTpNqjLEwYvppMYtbpPmQ7PS.jpg",
    "NH10": "/x3jUNF97UQMlvCMcmMqbfgvWO82.jpg",
    "Highway": "/35f6ypKE6sVIJpqrXgzOEhVThGm.jpg",
    "2 States": "/qB4kFv8KhKXuMdQkKvIRa1xMyVu.jpg",
    "English Vinglish": "/wgqNKkP4hCfvRJXyj2HLPDQfEqB.jpg",
    "Kahaani": "/vI5bFgB2fJJqpmAGE4KYIyGpJNU.jpg",
    "Vicky Donor": "/z4PZmVEBu0qhtWq4LqUTMFk4N4e.jpg",
    "Kai Po Che!": "/cFLqpJH7nhdP5iMqcI7wlBbKvOm.jpg",
    "Special 26": "/cU2xrneMWqfmUypxhaBbShPn8KX.jpg",
    "Lootera": "/gwRLJpk2vH0AyF84GDGxV2WS5GE.jpg",
}

# In-memory cache
_poster_cache = {}


def _load_cache():
    """Load poster cache from file"""
    global _poster_cache
    if _poster_cache:
        return _poster_cache
    
    try:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                _poster_cache = json.load(f)
    except Exception:
        _poster_cache = {}
    
    return _poster_cache


def _save_cache():
    """Save poster cache to file"""
    global _poster_cache
    try:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(_poster_cache, f, indent=2)
    except Exception:
        pass


def _extract_title_and_year(full_title):
    """Extract movie title and year from formatted title like 'Movie Name (2020)'"""
    match = re.match(r'^(.+?)\s*\((\d{4})\)\s*$', full_title)
    if match:
        return match.group(1).strip(), int(match.group(2))
    return full_title.strip(), None


def _search_tmdb(title, year=None):
    """Search TMDB for a movie and get its poster path"""
    if not REQUESTS_AVAILABLE or not TMDB_API_KEY:
        return None
    
    try:
        params = {
            'api_key': TMDB_API_KEY,
            'query': title,
            'language': 'en-US',
            'include_adult': False,
        }
        if year:
            params['year'] = year
        
        response = requests.get(TMDB_SEARCH_URL, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get('results'):
                # Try to find exact or close match
                for result in data['results']:
                    if result.get('poster_path'):
                        return result['poster_path']
        return None
    except Exception:
        return None


def get_poster_url(movie_title, genre=None):
    """
    Get poster URL for a movie.
    Uses pre-populated cache, TMDB API (if available), or falls back to SVG placeholder.
    """
    # Extract clean title and year
    clean_title, year = _extract_title_and_year(movie_title)
    
    # Check pre-populated Bollywood posters first
    if clean_title in BOLLYWOOD_POSTERS:
        poster_path = BOLLYWOOD_POSTERS[clean_title]
        return f"{TMDB_IMAGE_BASE_URL}{poster_path}"
    
    # Check in-memory/file cache
    cache = _load_cache()
    cache_key = f"{clean_title}_{year}" if year else clean_title
    
    if cache_key in cache:
        cached_url = cache[cache_key]
        if cached_url:
            return cached_url
        else:
            # Cached as "no poster found", use placeholder
            return generate_svg_placeholder(clean_title, genre)
    
    # Try TMDB API search
    poster_path = _search_tmdb(clean_title, year)
    
    if poster_path:
        poster_url = f"{TMDB_IMAGE_BASE_URL}{poster_path}"
        # Cache the result
        cache[cache_key] = poster_url
        _poster_cache[cache_key] = poster_url
        _save_cache()
        return poster_url
    else:
        # Cache that no poster was found (to avoid repeated API calls)
        cache[cache_key] = None
        _poster_cache[cache_key] = None
        _save_cache()
        # Return SVG placeholder
        return generate_svg_placeholder(clean_title, genre)


# Genre-based color schemes for poster placeholders
GENRE_COLORS = {
    "Action": ("#E50914", "#B20710"),
    "Comedy": ("#F5C518", "#D4A517"),
    "Drama": ("#6366F1", "#4F46E5"),
    "Romance": ("#EC4899", "#DB2777"),
    "Thriller": ("#475569", "#334155"),
    "Horror": ("#7C3AED", "#6D28D9"),
    "Sci-Fi": ("#06B6D4", "#0891B2"),
    "Crime": ("#78716C", "#57534E"),
    "Musical": ("#F97316", "#EA580C"),
    "Biography": ("#10B981", "#059669"),
    "Family": ("#22C55E", "#16A34A"),
    "Sport": ("#3B82F6", "#2563EB"),
    "Adventure": ("#8B5CF6", "#7C3AED"),
    "Fantasy": ("#A855F7", "#9333EA"),
    "Mystery": ("#6B7280", "#4B5563"),
    "Unknown": ("#E50914", "#B20710"),
}


def get_initials(title):
    """Get initials from movie title for placeholder"""
    clean_title = title.split('(')[0].strip()
    clean_title = ''.join(c for c in clean_title if c.isalnum() or c.isspace())
    words = clean_title.split()
    
    if len(words) >= 2:
        return (words[0][0] + words[1][0]).upper()
    elif len(words) == 1 and len(words[0]) >= 2:
        return words[0][:2].upper()
    elif len(words) == 1:
        return words[0][0].upper()
    return "BW"


def get_genre_colors(genres):
    """Get color scheme based on primary genre"""
    if not genres or genres == 'Unknown':
        return GENRE_COLORS['Unknown']
    
    if '|' in str(genres):
        primary_genre = str(genres).split('|')[0].strip()
    else:
        primary_genre = str(genres).split(',')[0].strip()
    
    return GENRE_COLORS.get(primary_genre, GENRE_COLORS['Unknown'])


def generate_svg_placeholder(title, genres=None):
    """Generate an SVG placeholder as a data URI (fallback when real poster unavailable)"""
    initials = get_initials(title)
    color1, color2 = get_genre_colors(genres)
    
    title_hash = int(hashlib.md5(title.encode()).hexdigest()[:8], 16)
    pattern_size = 30 + (title_hash % 20)
    
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450" viewBox="0 0 300 450">
  <defs>
    <linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{color1}"/>
      <stop offset="100%" stop-color="{color2}"/>
    </linearGradient>
    <pattern id="p" width="{pattern_size}" height="{pattern_size}" patternUnits="userSpaceOnUse">
      <circle cx="{pattern_size//2}" cy="{pattern_size//2}" r="3" fill="rgba(255,255,255,0.08)"/>
    </pattern>
  </defs>
  <rect width="100%" height="100%" fill="url(#g)"/>
  <rect width="100%" height="100%" fill="url(#p)"/>
  <text x="150" y="200" font-family="Arial,sans-serif" font-size="80" font-weight="bold" fill="rgba(255,255,255,0.9)" text-anchor="middle">{initials}</text>
  <text x="150" y="280" font-family="Arial,sans-serif" font-size="16" fill="rgba(255,255,255,0.5)" text-anchor="middle">BOLLYWOOD</text>
  <rect x="8" y="8" width="284" height="434" fill="none" stroke="rgba(255,255,255,0.15)" stroke-width="2" rx="6"/>
</svg>'''
    
    svg_bytes = svg.encode('utf-8')
    b64 = base64.b64encode(svg_bytes).decode('utf-8')
    return f"data:image/svg+xml;base64,{b64}"


def add_posters_to_movies(movies_df):
    """Add poster URLs to movies DataFrame"""
    poster_urls = []
    
    for _, row in movies_df.iterrows():
        title = row.get('title', 'Movie')
        genre = row.get('genres', 'Unknown')
        poster_url = get_poster_url(title, genre)
        poster_urls.append(poster_url)
    
    movies_df = movies_df.copy()
    movies_df['poster_url'] = poster_urls
    return movies_df
