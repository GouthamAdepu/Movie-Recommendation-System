// BollywoodRec - Main JavaScript
// Modern Bollywood Movie Recommendation System

document.addEventListener('DOMContentLoaded', function() {
    // Initialize components
    initNavbarScroll();
    initTooltips();
    initSmoothScroll();
    initAnimations();
    initSearchEnhancements();
});

// Navbar scroll effect
function initNavbarScroll() {
    const navbar = document.querySelector('.navbar');
    if (!navbar) return;
    
    // Add shadow on scroll
    window.addEventListener('scroll', function() {
        if (window.scrollY > 50) {
            navbar.style.boxShadow = '0 4px 20px rgba(0, 0, 0, 0.3)';
            navbar.style.borderBottom = 'none';
        } else {
            navbar.style.boxShadow = 'none';
            navbar.style.borderBottom = '1px solid #333333';
        }
    });
}

// Initialize Bootstrap tooltips
function initTooltips() {
    const tooltipTriggerList = document.querySelectorAll('[data-bs-toggle="tooltip"]');
    tooltipTriggerList.forEach(function(tooltipTriggerEl) {
        new bootstrap.Tooltip(tooltipTriggerEl);
    });
}

// Smooth scroll for anchor links
function initSmoothScroll() {
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            const href = this.getAttribute('href');
            if (href === '#') return;
            
            e.preventDefault();
            const target = document.querySelector(href);
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
}

// Fade in animations on scroll
function initAnimations() {
    const observerOptions = {
        root: null,
        rootMargin: '0px',
        threshold: 0.1
    };
    
    const observer = new IntersectionObserver(function(entries) {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = '1';
                entry.target.style.transform = 'translateY(0)';
                observer.unobserve(entry.target);
            }
        });
    }, observerOptions);
    
    document.querySelectorAll('.movie-card, .feature-card').forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(20px)';
        el.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
        observer.observe(el);
    });
}

// Enhanced search functionality
function initSearchEnhancements() {
    const searchInput = document.getElementById('searchInput');
    if (!searchInput) return;
    
    let searchTimeout;
    
    searchInput.addEventListener('input', function() {
        clearTimeout(searchTimeout);
        const query = this.value.trim();
        
        if (query.length < 2) return;
        
        // Add visual feedback
        this.style.borderColor = '#E50914';
        
        searchTimeout = setTimeout(() => {
            this.style.borderColor = '';
        }, 300);
    });
    
    // Add focus effects
    searchInput.addEventListener('focus', function() {
        this.parentElement.style.transform = 'scale(1.02)';
    });
    
    searchInput.addEventListener('blur', function() {
        this.parentElement.style.transform = 'scale(1)';
    });
}

// API helper functions
const API = {
    // Get movie recommendations
    async getRecommendations(userId, nRecommendations = 10, strategy = 'weighted') {
        try {
            const response = await fetch('/api/recommend', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    user_id: userId,
                    n_recommendations: nRecommendations,
                    strategy: strategy
                })
            });
            return await response.json();
        } catch (error) {
            console.error('Error fetching recommendations:', error);
            throw error;
        }
    },
    
    // Get similar movies
    async getSimilarMovies(movieId, nSimilar = 10) {
        try {
            const response = await fetch('/api/similar', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    movie_id: movieId,
                    n_similar: nSimilar
                })
            });
            return await response.json();
        } catch (error) {
            console.error('Error fetching similar movies:', error);
            throw error;
        }
    },
    
    // Search movies
    async searchMovies(query, limit = 10) {
        try {
            const response = await fetch(`/api/search?q=${encodeURIComponent(query)}&limit=${limit}`);
            return await response.json();
        } catch (error) {
            console.error('Error searching movies:', error);
            throw error;
        }
    },
    
    // Get stats
    async getStats() {
        try {
            const response = await fetch('/api/stats');
            return await response.json();
        } catch (error) {
            console.error('Error fetching stats:', error);
            throw error;
        }
    }
};

// Utility functions
const Utils = {
    // Format number with commas
    formatNumber(num) {
        return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    },
    
    // Truncate text
    truncate(text, maxLength) {
        if (text.length <= maxLength) return text;
        return text.substring(0, maxLength) + '...';
    },
    
    // Debounce function
    debounce(func, wait) {
        let timeout;
        return function executedFunction(...args) {
            const later = () => {
                clearTimeout(timeout);
                func(...args);
            };
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
        };
    },
    
    // Show loading spinner (dark theme)
    showLoading(element) {
        element.innerHTML = `
            <div class="text-center py-5">
                <div class="spinner-border" role="status" style="color: #E50914;">
                    <span class="visually-hidden">Loading...</span>
                </div>
                <p class="mt-3 text-muted">Loading...</p>
            </div>
        `;
    },
    
    // Show error message (dark theme)
    showError(element, message) {
        element.innerHTML = `
            <div class="alert" style="background: rgba(229, 9, 20, 0.15); color: #ff6b6b; border: 1px solid rgba(229, 9, 20, 0.3); border-radius: 12px;">
                <i class="fas fa-exclamation-circle me-2"></i>${message}
            </div>
        `;
    },
    
    // Show success message (dark theme)
    showSuccess(element, message) {
        element.innerHTML = `
            <div class="alert" style="background: rgba(70, 211, 105, 0.15); color: #46d369; border: 1px solid rgba(70, 211, 105, 0.3); border-radius: 12px;">
                <i class="fas fa-check-circle me-2"></i>${message}
            </div>
        `;
    },
    
    // Generate star rating HTML
    generateStars(rating) {
        const fullStars = Math.floor(rating);
        const halfStar = rating % 1 >= 0.5;
        const emptyStars = 5 - fullStars - (halfStar ? 1 : 0);
        
        let html = '';
        for (let i = 0; i < fullStars; i++) {
            html += '<i class="fas fa-star" style="color: #f5c518;"></i>';
        }
        if (halfStar) {
            html += '<i class="fas fa-star-half-alt" style="color: #f5c518;"></i>';
        }
        for (let i = 0; i < emptyStars; i++) {
            html += '<i class="far fa-star" style="color: #f5c518;"></i>';
        }
        return html;
    },
    
    // Generate genre badges HTML
    generateGenreBadges(genres, maxCount = 3) {
        const genreList = genres.split(', ');
        let html = genreList.slice(0, maxCount)
            .map(g => `<span class="badge bg-secondary me-1">${g}</span>`)
            .join('');
        
        if (genreList.length > maxCount) {
            html += `<span class="badge" style="background: #333333; color: #b3b3b3;">+${genreList.length - maxCount}</span>`;
        }
        return html;
    }
};

// Movie card template
function createMovieCard(movie) {
    return `
        <div class="col-md-6 col-lg-4 mb-4">
            <div class="card h-100 movie-card shadow-sm">
                <div class="card-body">
                    <h5 class="card-title">
                        <a href="/movie/${movie.id}" class="text-decoration-none">${movie.title}</a>
                    </h5>
                    <div class="mb-2">
                        ${Utils.generateGenreBadges(movie.genres)}
                    </div>
                    <div class="d-flex justify-content-between align-items-center">
                        <span class="badge bg-warning text-dark">
                            <i class="fas fa-star me-1"></i>${movie.avg_rating.toFixed(1)}
                        </span>
                        <small class="text-muted">${movie.num_ratings} ratings</small>
                    </div>
                </div>
            </div>
        </div>
    `;
}

// Recommendation card template
function createRecommendationCard(movie, index) {
    const sourceColor = movie.source === 'hybrid' ? 'primary' : 
                       movie.source === 'collaborative' ? 'success' : 'info';
    return `
        <div class="card mb-3 movie-result-card">
            <div class="card-body">
                <div class="row align-items-center">
                    <div class="col-auto">
                        <div class="rank-badge">${index + 1}</div>
                    </div>
                    <div class="col">
                        <h5 class="mb-1">
                            <a href="/movie/${movie.id}" class="text-decoration-none">${movie.title}</a>
                        </h5>
                        <div class="mb-2">
                            ${Utils.generateGenreBadges(movie.genres)}
                        </div>
                        <div class="d-flex align-items-center gap-3">
                            <span class="badge bg-warning text-dark">
                                <i class="fas fa-star me-1"></i>${movie.avg_rating}
                            </span>
                            <small class="text-muted">${movie.num_ratings} ratings</small>
                            <span class="badge bg-${sourceColor}">${movie.source}</span>
                        </div>
                    </div>
                    <div class="col-auto text-end">
                        <div class="score-badge">
                            <small class="text-muted">Score</small>
                            <div class="h4 mb-0 text-primary">${(movie.score * 100).toFixed(0)}%</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    `;
}

// Export for use in other scripts
window.API = API;
window.Utils = Utils;
window.createMovieCard = createMovieCard;
window.createRecommendationCard = createRecommendationCard;
