
# AniTwist 🎌
<img src="images/animep.jpg" alt="Demo" width="600">

### Discover Your Next Favourite Anime

**AniTwist** is a Machine Learning-powered anime recommendation system designed to help anime lovers discover their next favourite show.

Ever spend more time deciding what anime to watch than actually watching one? AniTwist solves that problem by recommending anime based on your interests, favourite titles, and preferred genres.

🌐 **Live Demo:** https://anime-recommender-system-free.vercel.app/

📂 **GitHub Repository:** https://github.com/Erehh-A/anime-recommender-system

---

## ✨ Features

- **Beginner Mode:** Discover anime through curated starter packs, genres, and episode preferences.
- **Experienced Mode:** Get personalized recommendations using multiple favourite anime.
- **Anime Discovery:** Explore currently releasing, upcoming, and recently released anime.
- **Smart Recommendations:** Combines content similarity, ratings, and popularity for better ranking.
- **Rating Filters:** Sort recommendations by highest or lowest MAL ratings.
- **Anime Search:** Search and select anime to build your preference profile.
- **Responsive UI:** A cyberpunk-inspired interface designed for desktop and mobile.

## 🧠 How It Works

AniTwist uses a content-based recommendation approach:

1. **Data Processing:** Anime metadata and descriptions are cleaned and prepared.
2. **TF-IDF Vectorization:** Genres and synopsis are converted into numerical feature vectors.
3. **Cosine Similarity:** Finds anime with similar content and characteristics.
4. **Hybrid Ranking:** Recommendations are ranked using similarity, quality, and popularity.

The hybrid ranking formula uses:

\[
Score = 0.85S_{sim} + 0.10S_{quality} + 0.05S_{popularity}
\]

The system also uses sparse matrix operations and franchise diversification to improve recommendation efficiency and variety.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python, JavaScript |
| Machine Learning | Scikit-learn, TF-IDF, Cosine Similarity |
| Data Processing | Pandas, NumPy, SciPy |
| Backend | FastAPI |
| Frontend | React, Vite, CSS |
| Data Source | Kaggle Anime Dataset, AniList API |
| Deployment | Render, Vercel |

## 🏗️ Architecture

```text
React + Vite Frontend
        |
        | HTTP / JSON
        v
    FastAPI Backend
        |
        v
 Recommendation Service
        |
        +-- Similarity Engine
        |
        +-- Hybrid Ranking Engine
        |
        +-- TF-IDF Vectorizer
        |
        +-- Sparse TF-IDF Matrix
        |
        +-- Anime Catalog
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Erehh-A/anime-recommender-system.git
cd anime-recommender-system
```

### 2. Set up the Python backend

```bash
python -m venv venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend documentation: `http://127.0.0.1:8000/docs`

### 3. Set up the frontend

Open another terminal:

```bash
cd frontend
npm install
```

Create a `.env` file inside `frontend/`:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the development server:

```bash
npm run dev
```

Open the local URL displayed by Vite.

## 📊 Dataset & Model

- Original dataset: Kaggle Anime Dataset 2023.
- Additional metadata and discovery information: AniList.
- Recommendation catalog: Approximately 20,979 anime records.
- TF-IDF feature space: 5,000 features.
- Similarity computation: Sparse cosine similarity.
- Ranking: 85% similarity, 10% quality, 5% popularity.

## 🔮 Future Improvements

- User accounts and saved recommendation profiles.
- Watchlists and recommendation history.
- More personalized recommendation strategies.
- Improved anime artwork coverage.

## 👩‍💻 Author

**Sneha Awasthi**

Computer Science Engineering Student | Machine Learning & Full-Stack Development Enthusiast

If you like AniTwist, consider giving the repository a ⭐!

---

*Built with Python, Machine Learning, and a love for anime. アニメの世界へようこそ！*