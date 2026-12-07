from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Movie Recommendation System", layout="wide")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

@st.cache_data
def load_data():
    ratings_df = pd.read_csv(DATA_DIR / "cleaned_ratings_movies.csv")
    movies_df = pd.read_csv(DATA_DIR / "movies.csv")
    recs_df = pd.read_csv(DATA_DIR / "top10_user_recommendations.csv")
    metrics_df = pd.read_csv(DATA_DIR / "model_evaluation_metrics.csv")
    history_df = pd.read_csv(DATA_DIR / "sgd_training_history.csv")

    emb = np.load(DATA_DIR / "movie_embeddings.npz")
    movie_ids = emb["movie_ids"]
    Q = emb["Q"]
    rating_counts = emb["rating_counts"]

    return ratings_df, movies_df, recs_df, metrics_df, history_df, movie_ids, Q, rating_counts

ratings_df, movies_df, recs_df, metrics_df, history_df, movie_ids, Q, rating_counts = load_data()

st.title("Movie Recommendation System (SGD Matrix Factorization)")
st.caption(
    "From-scratch NumPy Matrix Factorization (SGD with bias terms & L2 regularization) on MovieLens 100K."
)

# Top KPI row
global_row = metrics_df[metrics_df["model"] == "Global-Mean Baseline"].iloc[0]
bias_row = metrics_df[metrics_df["model"] == "Bias Baseline"].iloc[0]
best_sgd = metrics_df[metrics_df["model"] == "SGD Matrix Factorization"].sort_values("RMSE").iloc[0]

rmse_gain_global = ((global_row["RMSE"] - best_sgd["RMSE"]) / global_row["RMSE"]) * 100
p10_gain_bias = ((best_sgd["Precision@10"] - bias_row["Precision@10"]) / bias_row["Precision@10"]) * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Ratings", f"{len(ratings_df):,}")
col2.metric(f"Best SGD RMSE (k={int(best_sgd['k_factors'])})", f"{best_sgd['RMSE']:.4f}", f"-{rmse_gain_global:.1f}% vs Global")
col3.metric("Best Precision@10", f"{best_sgd['Precision@10']:.4f}", f"+{p10_gain_bias:.1f}% vs Bias")
col4.metric("Best NDCG@10", f"{best_sgd['NDCG@10']:.4f}")

tab1, tab2, tab3 = st.tabs([
    "Personalized Recommendations",
    "Similar-Movie Search",
    "Model Evaluation & Learning Curve"
])

# --- TAB 1: Personalized User Recommendations ---
with tab1:
    ctrl_col1, ctrl_col2 = st.columns(2)
    user_ids = sorted(recs_df["userId"].unique())
    selected_user = ctrl_col1.selectbox("Select User ID", user_ids, index=0)

    all_genres = sorted(
        {g for genres in recs_df["genres"].dropna() for g in genres.split("|") if g != "(no genres listed)"}
    )
    selected_genre = ctrl_col2.selectbox("Filter Recommendations by Genre", ["All Genres"] + all_genres)

    user_recs = recs_df[recs_df["userId"] == selected_user].copy()
    if selected_genre != "All Genres":
        user_recs = user_recs[user_recs["genres"].str.contains(selected_genre, na=False)]

    user_history = (
        ratings_df[ratings_df["userId"] == selected_user]
        .sort_values(by=["rating", "timestamp"], ascending=[False, False])[["title", "genres", "rating"]]
        .head(10)
    )

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader(f"Top Recommendations for User {selected_user}")
        if user_recs.empty:
            st.info("No Top-10 recommendations match that genre for this user. Choose 'All Genres' to view all.")
        else:
            st.dataframe(user_recs[["rank", "title", "genres", "predicted_rating"]], hide_index=True)
            fig_recs = px.bar(
                user_recs.sort_values("predicted_rating"),
                x="predicted_rating",
                y="title",
                orientation="h",
                color="predicted_rating",
                color_continuous_scale="Viridis",
                title="Predicted Rating by Recommended Movie",
                labels={"predicted_rating": "Predicted Rating", "title": ""},
            )
            fig_recs.update_layout(coloraxis_showscale=False, height=380)
            st.plotly_chart(fig_recs)

    with right_col:
        st.subheader(f"User {selected_user}'s Highest-Rated Watched Movies")
        st.dataframe(user_history, hide_index=True)

        rating_dist = ratings_df["rating"].value_counts().sort_index().reset_index()
        rating_dist.columns = ["rating", "count"]
        fig_dist = px.bar(
            rating_dist,
            x="rating",
            y="count",
            title="Overall Dataset Rating Distribution",
            labels={"rating": "Rating", "count": "Number of Ratings"},
        )
        fig_dist.update_layout(height=380)
        st.plotly_chart(fig_dist)

# --- TAB 2: Similar-Movie Search (Cosine Similarity on Learned Latent Vectors) ---
with tab2:
    st.subheader("Find Similar Movies Using Learned SGD Latent Vectors")
    movie_lookup = movies_df.set_index("movieId")[["title", "genres"]].to_dict("index")

    search_col1, search_col2 = st.columns([2, 1])
    min_ratings = search_col2.slider("Minimum Ratings per Movie", min_value=5, max_value=100, value=20, step=5)

    eligible_indices = [i for i, c in enumerate(rating_counts) if c >= min_ratings and movie_ids[i] in movie_lookup]
    title_to_idx = {movie_lookup[movie_ids[i]]["title"]: i for i in eligible_indices}
    sorted_titles = sorted(title_to_idx.keys())

    default_idx = sorted_titles.index("Toy Story (1995)") if "Toy Story (1995)" in sorted_titles else 0
    selected_title = search_col1.selectbox("Search or Pick a Movie", sorted_titles, index=default_idx)

    target_idx = title_to_idx[selected_title]
    target_genres = movie_lookup[movie_ids[target_idx]]["genres"]
    st.caption(f"Selected: **{selected_title}** | Genres: `{target_genres}` | Ratings: `{int(rating_counts[target_idx])}`")

    Q_norm = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-10)
    sims = Q_norm @ Q_norm[target_idx]
    sims[target_idx] = -1.0
    sims[rating_counts < min_ratings] = -1.0

    top_sim_indices = [i for i in np.argsort(sims)[::-1][:10] if sims[i] > -1.0]
    sim_df = pd.DataFrame([
        {
            "Rank": rank,
            "Title": movie_lookup[movie_ids[i]]["title"],
            "Genres": movie_lookup[movie_ids[i]]["genres"],
            "Cosine Similarity": round(float(sims[i]), 3),
            "Rating Count": int(rating_counts[i]),
        }
        for rank, i in enumerate(top_sim_indices, start=1)
    ])

    sim_col1, sim_col2 = st.columns([1.1, 1])
    with sim_col1:
        st.dataframe(sim_df, hide_index=True)
    with sim_col2:
        fig_sim = px.bar(
            sim_df.sort_values("Cosine Similarity"),
            x="Cosine Similarity",
            y="Title",
            orientation="h",
            color="Cosine Similarity",
            color_continuous_scale="Teal",
            title=f"Top 10 Movies Similar to {selected_title}",
            labels={"Title": ""},
        )
        fig_sim.update_layout(coloraxis_showscale=False, height=400)
        st.plotly_chart(fig_sim)

# --- TAB 3: Model Evaluation & Learning Curve ---
with tab3:
    st.subheader("Baseline vs. SGD Matrix Factorization Performance")
    chart_df = metrics_df.copy()
    chart_df["label"] = chart_df.apply(
        lambda r: r["model"] if r["k_factors"] == 0 else f"SGD (k={int(r['k_factors'])})",
        axis=1,
    )

    eval_col1, eval_col2 = st.columns(2)
    with eval_col1:
        fig_rmse = px.bar(
            chart_df,
            x="label",
            y="RMSE",
            color="model",
            text="RMSE",
            title="Test Set RMSE (Lower is Better)",
            labels={"label": "Model"},
        )
        fig_rmse.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_rmse.update_layout(yaxis_range=[0, chart_df["RMSE"].max() * 1.15])
        st.plotly_chart(fig_rmse)

    with eval_col2:
        fig_p10 = px.bar(
            chart_df,
            x="label",
            y="Precision@10",
            color="model",
            text="Precision@10",
            title="Test Set Precision@10 (Higher is Better)",
            labels={"label": "Model"},
        )
        fig_p10.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_p10.update_layout(yaxis_range=[0, chart_df["Precision@10"].max() * 1.2])
        st.plotly_chart(fig_p10)

    st.subheader(f"SGD Learning Curve (k={int(best_sgd['k_factors'])}): Train vs. Test RMSE per Epoch")
    fig_curve = px.line(
        history_df,
        x="epoch",
        y=["train_rmse", "test_rmse"],
        markers=True,
        labels={"epoch": "Epoch", "value": "RMSE", "variable": "Split"},
    )
    st.plotly_chart(fig_curve)

    st.subheader("Full Evaluation Results Table")
    st.dataframe(metrics_df.sort_values("RMSE"), hide_index=True)