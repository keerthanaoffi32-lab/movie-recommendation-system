# Movie Recommendation System (Matrix Factorization from Scratch)

**Live Demo:** [Open Interactive Dashboard](https://movie-recommendation-mf.streamlit.app)

An end-to-end movie recommendation engine built from scratch in **Python** and **NumPy** using **Stochastic Gradient Descent (SGD) Matrix Factorization** with user/item bias terms and L2 regularization, paired with an interactive **Streamlit** app for personalized recommendations and cosine-similarity movie search.

## Dataset
- **Source:** MovieLens `ml-latest-small` (GroupLens)
- **Scale:** 100,836 ratings across 610 users and 9,724 movies (rating scale `0.5`–`5.0`)
- **Split:** 80% Train (`80,668` ratings) / 20% Test (`20,168` ratings)

## Method
Each user $u$ and movie $i$ is represented by learned bias terms ($b_u, b_i$) and $k$-dimensional latent vectors ($p_u, q_i \in \mathbb{R}^k$):

$$\hat{r}_{ui} = \mu + b_u + b_i + p_u \cdot q_i$$

Parameters are trained from scratch in NumPy by minimizing regularized squared error with SGD:

$$\min_{b_u, b_i, P, Q} \sum_{(u, i) \in \mathcal{R}} \left(r_{ui} - \hat{r}_{ui}\right)^2 + \lambda \left(b_u^2 + b_i^2 + \Vert{}p_u\Vert{}_2^2 + \Vert{}q_i\Vert{}_2^2\right)$$

- **Hyperparameters tuned:** Latent factors $k \in \{10, 20, 50\}$, learning rate $\eta = 0.007$, L2 regularization $\lambda = 0.05$, 20 epochs.
- **Similar-Movie Search:** Computes cosine similarity across normalized learned movie latent vectors ($Q$) with a configurable minimum rating-count threshold.

## Evaluation Results (20% Holdout Test Set)

| Model | Latent Factors ($k$) | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global-Mean Baseline | 0 | 1.0488 | 0.8316 | 0.0012 | 0.0005 | 0.0010 |
| Bias Baseline ($\mu + b_u + b_i$) | 0 | 0.8778 | 0.6707 | 0.0216 | 0.0188 | 0.0255 |
| SGD Matrix Factorization | 10 | 0.8775 | 0.6705 | 0.0226 | 0.0190 | 0.0371 |
| SGD Matrix Factorization | 20 | 0.8756 | 0.6691 | 0.0251 | 0.0194 | 0.0396 |
| **SGD Matrix Factorization (Best)** | **50** | **0.8735** | **0.6670** | **0.0273** | **0.0200** | **0.0443** |

### Key Takeaways
- Reduced test **RMSE by 16.7%** compared to the Global-Mean Baseline (`1.0488` → `0.8735`).
- Improved **Precision@10 by 26.4%** (`0.0216` → `0.0273`) and **NDCG@10 by 73.7%** (`0.0255` → `0.0443`) over the regularized Bias Baseline.

## Interactive Streamlit App
The dashboard (`dashboard/app.py`) includes three tabs:
1. **Personalized Recommendations:** Select any User ID and filter Top-10 unseen recommendations by genre alongside the user's top-rated watch history.
2. **Similar-Movie Search:** Pick any movie and adjust the minimum rating count to explore the 10 closest titles in learned latent space.
3. **Model Evaluation & Learning Curve:** Interactive RMSE, Precision@10, and Train vs. Test RMSE epoch plots.

![Personalized Recommendations](assets/dashboard_recommendations.png)
![Similar-Movie Search](assets/dashboard_similar_movies.png)

## Project Structure
```text
movie-recommendation-system/
├── assets/
│   ├── dashboard_recommendations.png
│   └── dashboard_similar_movies.png
├── dashboard/
│   └── app.py
├── data/
│   ├── cleaned_ratings_movies.csv
│   ├── model_evaluation_metrics.csv
│   ├── movie_embeddings.npz
│   ├── movies.csv
│   ├── ratings.csv
│   ├── sgd_training_history.csv
│   └── top10_user_recommendations.csv
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb
│   ├── 02_matrix_factorization_model.ipynb
│   └── 03_sgd_matrix_factorization.ipynb
├── requirements.txt
└── README.md
```

## How to Run Locally
```bash
git clone https://github.com/keerthanaoffi32-lab/movie-recommendation-system.git
cd movie-recommendation-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```
