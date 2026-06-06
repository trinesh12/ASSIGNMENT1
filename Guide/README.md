# Movie Recommendation System

<p align="center">
  <img src="Logo.jpeg" alt="Movie Recommendation System Logo" width="800">
</p>

An end-to-end, high-performance Movie Recommendation System that combines **Content-Based Filtering**, **Collaborative Filtering** (User-User & Movie-Movie), and state-of-the-art **Matrix Factorization** techniques (SVD, SVD++, KNN Baseline, Slope One) stacked into a hybrid **XGBoost Regressor** to predict user ratings and recommend personalized movies.

---

## 📌 Project Overview

This project is structured as a comprehensive, step-by-step guide to building a hybrid movie recommendation system. Recommender systems are at the core of modern digital platforms (like Netflix, YouTube, and Amazon) to drive user engagement.

By combining different recommendation methodologies, this project overcomes the classic limitations of individual models, such as the **cold-start problem** and **sparsity issue**, to deliver highly accurate, personalized movie recommendations.

---

## 🛠️ Tech Stack

*   **Language:** Python 3.8+
*   **Data Manipulation:** Pandas, NumPy
*   **Machine Learning & Modeling:** Scikit-learn, Surprise (scikit-surprise), XGBoost
*   **Data Visualization:** Matplotlib, Seaborn
*   **Development Environment:** Jupyter Notebook

---

## 🔄 Step-by-Step Workflow

Building this recommendation engine follows a structured machine learning pipeline:

```mermaid
graph TD
    A[Data Collection] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Model Building]
    D --> E[Hybrid Stacking Model]
    E --> F[Recommendation Logic & Outputs]
```

### 1. Data Collection
The system uses the industry-standard **MovieLens Dataset** containing:
*   **Ratings Dataset:** `userId`, `movieId`, `rating` (from 0.5 to 5.0), and `timestamp`.
*   **Movies Dataset:** `movieId`, `title`, and `genres` (pipe-separated categories like Action|Sci-Fi|Thriller).

### 2. Data Preprocessing
*   **Data Cleaning:** Removing duplicate entries and verifying range constraints on ratings.
*   **Handling Sparsity:** Filtering out users who have rated very few movies and movies with very few ratings to reduce noise and enhance statistical relevance.
*   **Train-Test Split:** Splitting the dataset temporally or randomly (e.g., 80% train, 20% test) to ensure robust validation of predicted ratings.

### 3. Feature Engineering
To build a highly accurate hybrid regressor, we extract a variety of features from the rating patterns:
*   **Global Benchmarks:** Global average rating across all movies and users.
*   **User Average:** The average rating given by a specific user ($U_{avg}$).
*   **Movie Average:** The average rating received by a specific movie ($M_{avg}$).
*   **Similarity Features:** 
    *   Top-5 similar users' ratings for the target movie (represented as features `SUR1` to `SUR5`).
    *   Top-5 similar movies' ratings given by the target user (represented as features `SMR1` to `SMR5`).
*   **Collaborative / Matrix Factorization Baseline Predictions:** Out-of-fold rating predictions from algorithms like SVD, SVD++, KNN Baseline, and Slope One.

### 4. Model Building

Our recommendation system implements multiple layers of filtering:

#### A. Content-Based Filtering
Focuses on the attributes of the items (genres, tags, directors) to recommend items similar to what a user liked in the past.
1.  **Text Representation:** Genres are converted into a textual string.
2.  **TF-IDF Vectorization:** The genres are transformed into a numerical feature matrix representing the relative importance of each genre category.
3.  **Similarity Matrix:** A cosine similarity matrix is computed across all movies based on their TF-IDF vectors.

#### B. Collaborative Filtering (User-User & Movie-Movie)
Focuses on the relationship between users and items by leveraging rating history.
*   **User-User Collaborative Filtering:** Finds users with similar rating patterns and recommends movies they liked.
*   **Movie-Movie Collaborative Filtering:** Finds movies that have received similar ratings from the same users.

#### C. Hybrid Stacking Model (XGBoost)
We stack the content-based attributes, collaborative similarity features, and matrix factorization models together. We train an **XGBoost Regressor** on these features to predict the final rating a user would give to an unrated movie.

---

## 🧮 Mathematical Intuition: Calculating Similarity

To determine how similar two movies or two users are, we use **Cosine Similarity**. 

### The Cosine Similarity Formula
Cosine similarity measures the cosine of the angle between two multi-dimensional vectors in an inner product space. It ranges from **-1** (opposite) to **1** (identical), with **0** indicating orthogonality (no similarity).

$$\text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

### Intuitive Breakdown for Beginners
*   **For Content-Based Filtering:** Vector $\mathbf{A}$ and Vector $\mathbf{B}$ represent the TF-IDF weights of genres for Movie A and Movie B. If both are heavy on "Sci-Fi" and "Action", the angle $\theta$ between their vectors is very small, resulting in a cosine similarity score close to $1.0$.
*   **For Collaborative Filtering:** Vector $\mathbf{A}$ and Vector $\mathbf{B}$ represent the historical rating vectors of User A and User B. If they rated the same movies similarly, their vectors point in nearly the same direction, yielding high similarity.

---

## 📈 Results / Output

Here are the visual representations of the model training steps, similarity outputs, and final recommendation lists.

### 1. Collaborative Similarity Matrices
The engine computes similarity matrices to find the nearest neighbors for users and movies.

*   **User-User Similarity Output:** Finding the top 5 users most similar to `userId: 1` to leverage their historical preferences.
    ![User-User Similarity](M_2.JPG)

*   **Movie-Movie Similarity Output:** Querying movies similar to *"Superman"* based on rating patterns. The system successfully retrieves sequels and related Sci-Fi/Action blockbusters.
    ![Movie-Movie Similarity](M_1.JPG)

### 2. Model Performance & Evaluation
Multiple matrix factorization models (SVD, SVD++, KNN, Slope One) and baseline approaches are evaluated using Root Mean Squared Error (RMSE) and Mean Absolute Percentage Error (MAPE).

*   **Error Comparisons Across Models:**
    ![Model Comparison Chart](M_4.JPG)

*   **XGBoost Feature Importance:** The hybrid regressor's top features. The user and movie historical averages, along with user-user similarity features (`SUR1`, `SUR2`), contribute most heavily to predicting the final rating.
    ![Feature Importance Chart](M_3.JPG)

### 3. Final Recommendation List
Using the predicted ratings from the XGBoost stacked model, the system sorts the unseen movies and recommends the top-rated items for a given user.

*   **Top 10 Movie Recommendations for User 13514:**
    ![Final Predicted Recommendations](M_5.JPG)

### Example Output Explanation
1.  **Movie similarity:** In `![Movie-Movie Similarity](M_1.JPG)`, when query movie *"Superman"* is passed to the Movie-Movie similarity function, it successfully outputs classic sequels (*Superman II*, *Superman III*, *Superman IV*) and other highly similar Sci-Fi and Action movies in the database.
2.  **User Similarity:** In `![User-User Similarity](M_2.JPG)`, the array `[81275, 62235, 2595, 75328, 34101]` represents the unique IDs of the top 5 users who share the most similar movie-rating history with User 1.
3.  **Movie Recommendations:** In `![Final Predicted Recommendations](M_5.JPG)`, User 13514 is recommended classics like *The Shawshank Redemption* and *City of God* with highly precise predicted ratings of $4.30$ and $4.20$, matching their historical preference for highly rated Drama and Crime genres.

---

## 🚀 How to Run

Follow these simple steps to set up and run the recommendation system on your local machine:

### Prerequisites
Make sure you have Python installed (version 3.8 or higher is recommended).

### Steps

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/yourusername/movie-recommendation-system.git
    cd movie-recommendation-system
    ```

2.  **Install Required Libraries:**
    ```bash
    pip install pandas numpy scikit-learn scikit-surprise xgboost matplotlib seaborn
    ```

3.  **Run the Notebook:**
    Launch Jupyter Notebook and open the main project notebook:
    ```bash
    jupyter notebook
    ```
    Run all cells in `Movie_Recommendation_System.ipynb` to download the dataset, train the models, and generate recommendations.

---

## 🔮 Future Improvements

*   **Deep Learning (Neural Collaborative Filtering):** Implement multi-layer perceptrons (MLP) to learn non-linear user-item interactions.
*   **Dynamic Real-Time Recommendations:** Integrate streaming frameworks (e.g., Apache Kafka) to update user profiles and recommendation lists instantly as they click or rate movies.
*   **Scalability with PySpark:** Scale the item-similarity matrices to handle millions of users and movies using collaborative filtering on Apache Spark.
*   **Context-Aware Recommendations:** Integrate metadata such as time of day, day of the week, and user device to make recommendations even more contextual.
