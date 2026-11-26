"""
What Makes a Steam Game Well-Reviewed?
Streamlit app for the Data and Programming for Analytics final project.

The app only LOADS models and summary tables saved by the project notebook
(models/ and data/ folders). Nothing is retrained here.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter, MaxNLocator

# ---------------------------------------------------------------- setup
st.set_page_config(page_title="What Makes a Steam Game Well-Reviewed?", layout="wide")

BASE = Path(__file__).parent
BLUE, ORANGE, LIGHT, GRAY = "#1F4E79", "#E07B00", "#A8C5E2", "#9AA5B1"
MODEL_COLORS = {"Logistic Regression": GRAY, "Random Forest": ORANGE, "XGBoost": BLUE}
MODEL_FILES = {"Logistic Regression": "lr.pkl", "Random Forest": "rf.pkl", "XGBoost": "xgb.pkl"}
PCT = FuncFormatter(lambda v, _: f"{v:.0%}")

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


@st.cache_resource
def load_models():
    models = {name: joblib.load(BASE / "models" / f) for name, f in MODEL_FILES.items()}
    features = joblib.load(BASE / "models" / "features.pkl")
    return models, features


@st.cache_data
def load_data():
    d = BASE / "data"
    data = {
        "results": pd.read_csv(d / "results.csv", index_col=0),
        "roc": pd.read_csv(d / "roc_points.csv"),
        "means": pd.read_csv(d / "feature_means.csv", index_col=0)["mean"],
        "year": pd.read_csv(d / "year_summary.csv", index_col=0),
        "price": pd.read_csv(d / "price_summary.csv", index_col=0),
        "genre": pd.read_csv(d / "genre_rates.csv", index_col=0)["share"],
        "tag": pd.read_csv(d / "tag_rates.csv", index_col=0)["share"],
        "rq": pd.read_csv(d / "rq_summary.csv"),
        "agree": pd.read_csv(d / "feature_agreement.csv", index_col=0),
    }
    with open(d / "meta.json") as f:
        data["meta"] = json.load(f)
    return data


models, features = load_models()
D = load_data()
meta = D["meta"]
overall = meta["overall_share"]
res = D["results"]
best = meta["best_model"]


def nice(name):
    """genre_Action -> Action, tag_Pixel Graphics -> Pixel Graphics, release_year -> Release year."""
    if name.startswith(("genre_", "tag_")):
        return name.split("_", 1)[1]
    return name.replace("_", " ").capitalize()


def barh_vs_average(series, title, height=6):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(7, height))
    ax.barh(s.index, s.values, color=[BLUE if v >= overall else ORANGE for v in s.values])
    ax.axvline(overall, color=GRAY, linestyle="--", label=f"All games ({overall:.1%})")
    ax.xaxis.set_major_formatter(PCT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share well-reviewed")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- header
st.title("What Makes a Steam Game Well-Reviewed?")
st.caption("Data and Programming for Analytics · Final Project · "
           "Data: Steam Games Dataset (Fronkon Games, Kaggle)")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Executive Summary", "Descriptive Analytics", "Model Performance", "Interactive Prediction"])

# ================================================================ TAB 1
with tab1:
    st.header("Executive Summary")

    best_row = res.loc[best]
    base_acc = res.loc["Baseline (always 1)", "Accuracy"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Games analyzed", f"{meta['n_games']:,}", help="Steam games with at least 50 reviews")
    c2.metric("Well-reviewed (80%+ positive)", f"{overall:.1%}")
    c3.metric(f"Best model accuracy ({best})", f"{best_row['Accuracy']:.1%}",
              f"{(best_row['Accuracy'] - base_acc) * 100:+.1f} pts vs. guessing")
    c4.metric("Best model ROC-AUC", f"{best_row['ROC-AUC']:.3f}", help="0.5 = guessing, 1.0 = perfect")

    st.subheader("The question")
    st.markdown(
        "Every game on Steam shows a review label. A game needs at least 80% positive reviews "
        "(with 50 or more reviews) to be labeled *Very Positive*, and that label strongly affects "
        "whether new players buy it. Developers choose a game's genre, style, price and platforms "
        "long before anyone reviews it. **Can those store-page choices tell us in advance whether "
        "players will like the game?**")

    st.subheader("What we found")
    st.markdown(f"""
- **Yes, to a useful degree.** Using only what is visible on the store page, our best model correctly
  classifies **{best_row['Accuracy']:.0%}** of games, compared with {base_acc:.0%} by simply guessing
  that every game is well-reviewed.
- **Style beats genre.** Games described as *cute*, *2D*, *pixel art*, *puzzle*, *story rich* or with a
  *great soundtrack* are well-reviewed far more often. Large online games, especially
  *massively multiplayer* titles, are the riskiest.
- **Newer games review better.** The share of well-reviewed games dipped around 2014–2015, when Steam
  opened the store to many more games, and has risen every year since.
- **Price sweet spot.** Games priced \\$5–20 do best; free games and games over \\$40 do worst.
- **Independent studios hold their own.** Games from smaller publishers do slightly better than
  those from big publishers, but the difference is small.
""")

    st.subheader("What this means for developers")
    st.markdown("""
- Invest in a clear style and tone rather than chasing a popular genre.
- Treat large online, open-world or multiplayer projects as the highest-risk choice for reviews.
- A modest price is associated with the best reviews; free-to-play and premium pricing raise expectations.
""")

    st.subheader("Keep in mind")
    st.markdown("""
- The model cannot see gameplay quality or bugs, so about 3 in 10 predictions are still wrong.
- These are associations, not causes: adding a "cute" tag will not by itself make a game well-reviewed.
- Only games with at least 50 reviews were studied, so the results describe games that already found some players.
""")

# ================================================================ TAB 2
with tab2:
    st.header("Descriptive Analytics")
    st.markdown(f"Each chart compares a group of games with the average of all {meta['n_games']:,} games "
                f"(dashed line, {overall:.1%} well-reviewed). Blue = above average, orange = below.")

    # --- release year
    yr = D["year"]
    low_year = int(yr["mean"].idxmin())
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(yr.index, yr["mean"], marker="o", color=BLUE, linewidth=2)
    ax.axhline(overall, color=GRAY, linestyle="--", label=f"All games ({overall:.1%})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Release year")
    ax.set_ylabel("Share well-reviewed")
    ax.set_title("Well-reviewed share by release year", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(
        f"The share of well-reviewed games follows a U-shape: it falls to its lowest point in {low_year} "
        f"({yr.loc[low_year, 'mean']:.0%}) and climbs to {yr['mean'].iloc[-1]:.0%} in {int(yr.index[-1])}. "
        "The dip lines up with the years when Steam let far more games onto the store, and older games still "
        "being reviewed today are mostly the memorable ones. Years with fewer than 50 games are not shown.")

    # --- price
    pr = D["price"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bars = ax.bar(pr.index.astype(str), pr["mean"],
                  color=[BLUE if v >= overall else ORANGE for v in pr["mean"]], width=0.6)
    for b, (m_, n_) in zip(bars, pr[["mean", "count"]].values):
        ax.text(b.get_x() + b.get_width() / 2, m_ + 0.01, f"n={int(n_):,}", ha="center", fontsize=8)
    ax.axhline(overall, color=GRAY, linestyle="--")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 0.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Share well-reviewed")
    ax.set_title("Well-reviewed share by price", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    best_price = pr["mean"].idxmax()
    st.caption(
        f"Price has an inverted-U relationship with reviews: games priced {best_price} do best "
        f"({pr.loc[best_price, 'mean']:.0%}), while free games and the most expensive games do worst. "
        "Modestly priced games seem to set expectations they can meet, whereas free games often rely on "
        "in-game purchases and premium games face higher expectations.")

    # --- genres and tags
    col_a, col_b = st.columns(2)
    with col_a:
        st.pyplot(barh_vs_average(D["genre"].rename(index=nice), "By genre", height=6.5))
        st.caption(
            "Only a few genres beat the average, mainly Casual, Adventure and Indie, while most core "
            "genres such as RPG, Action, Simulation and Strategy fall below it. Massively Multiplayer "
            "games are by far the least likely to be well-reviewed.")
    with col_b:
        st.pyplot(barh_vs_average(D["tag"].rename(index=nice), "By tag (most common tags)", height=6.5))
        st.caption(
            "Tags separate games much more clearly than genres: tags about style and tone, such as Cute, "
            "Pixel Graphics and Funny, sit well above average. The only tags below average describe large or "
            "online games, such as Open World, Multiplayer and Shooter.")

    # --- RQ3 / RQ4
    rq = D["rq"]
    comps = list(dict.fromkeys(rq["comparison"]))
    fig, axes = plt.subplots(1, len(comps), figsize=(11, 3.8), sharey=True)
    for ax, comp in zip(axes, comps):
        part = rq[rq["comparison"] == comp]
        bars = ax.bar(part["group"], part["share"], color=[BLUE, LIGHT], width=0.6)
        for b, (s_, n_) in zip(bars, part[["share", "n"]].values):
            ax.text(b.get_x() + b.get_width() / 2, s_ + 0.01, f"{s_:.1%}\nn={int(n_):,}",
                    ha="center", fontsize=8)
        ax.axhline(overall, color=GRAY, linestyle="--")
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(comp, fontweight="bold")
    axes[0].yaxis.set_major_formatter(PCT)
    axes[0].set_ylabel("Share well-reviewed")
    fig.tight_layout()
    st.pyplot(fig)
    free = rq[rq["comparison"] == comps[0]].set_index("group")["share"]
    st.caption(
        f"Paid games are well-reviewed more often than free games ({free.iloc[0]:.1%} vs. {free.iloc[1]:.1%}), "
        "and games from smaller or self-labeled Indie studios do slightly better than those from big publishers. "
        "All three gaps are statistically significant (chi-square tests, p < 0.001), but the independent vs. "
        "big-publisher gap is only about 4 percentage points.")

# ================================================================ TAB 3
with tab3:
    st.header("Model Performance")
    st.markdown(
        f"We trained three models on {meta['n_train']:,} games and tested them once on "
        f"{meta['n_test']:,} games they had never seen. Each was tuned with 5-fold cross-validation, "
        "scored by ROC-AUC.")

    # --- comparison table
    st.subheader("Test-set comparison")
    show = res.copy()
    show["Accuracy"] = show["Accuracy"].map(lambda v: f"{v:.1%}")
    show["F1"] = show["F1"].map(lambda v: f"{v:.3f}")
    show["ROC-AUC"] = show["ROC-AUC"].map(lambda v: f"{v:.3f}")
    st.dataframe(show, width="stretch")
    st.caption(
        f"{best} is the best model, and both tree models clearly beat logistic regression. Price and release "
        "year have curved effects, which tree models can capture but a straight-line model cannot. The "
        "baseline always predicts 'well-reviewed', so any useful model must beat its accuracy.")

    col_a, col_b = st.columns(2)
    # --- ROC
    with col_a:
        st.subheader("ROC curves")
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for name, part in D["roc"].groupby("model", sort=False):
            ax.plot(part["fpr"], part["tpr"], color=MODEL_COLORS.get(name, GRAY), linewidth=2.2,
                    label=f"{name} (AUC = {res.loc[name, 'ROC-AUC']:.3f})")
        ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1, label="Random guess")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption(
            "Each curve shows how many well-reviewed games a model catches (y-axis) for a given rate of false "
            "alarms (x-axis). Curves closer to the top-left corner are better; the two tree models almost overlap.")

    # --- confusion matrix
    with col_b:
        st.subheader("Confusion matrix")
        cm_model = st.selectbox("Model", list(MODEL_FILES), index=list(MODEL_FILES).index(best), key="cm")
        cm = meta["confusion"][cm_model]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center", fontsize=13,
                        color="white" if mat[i, j] > mat.max() * 0.6 else BLUE)
        ax.set_xticks([0, 1], ["Not well-reviewed", "Well-reviewed"])
        ax.set_yticks([0, 1], ["Not well-reviewed", "Well-reviewed"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.grid(False)
        fig.tight_layout()
        st.pyplot(fig)
        recall = cm["tp"] / (cm["tp"] + cm["fn"])
        specificity = cm["tn"] / (cm["tn"] + cm["fp"])
        st.caption(
            f"{cm_model} finds {recall:.0%} of the truly well-reviewed games but correctly rejects only "
            f"{specificity:.0%} of the others. Its usual mistake is being too optimistic, because a store page "
            "cannot show the bugs or design problems behind most negative reviews.")

    # --- best hyperparameters
    st.subheader("Best hyperparameters")
    rows = []
    for name in MODEL_FILES:
        params = ", ".join(f"{k} = {v}" for k, v in meta["best_params"][name].items())
        rows.append({"Model": name, "Best hyperparameters": params,
                     "Cross-validated ROC-AUC": f"{meta['cv_auc'][name]:.3f}"})
    st.dataframe(pd.DataFrame(rows).set_index("Model"), width="stretch")
    st.caption(
        "Each model was tuned by grid search with 5-fold cross-validation on the training games only. "
        "These are the settings used by the saved models in this app.")

    # --- feature agreement
    st.subheader("Which features matter most?")
    agree = D["agree"].copy()
    agree.index = [nice(i) for i in agree.index]
    st.dataframe(agree, width="stretch")
    st.caption(
        "Each feature is ranked four ways (1 = most important): logistic regression, random forest, XGBoost "
        "and SHAP. Features in the top 10 of most rankings, led by the Cute tag and release year, are the ones "
        "we trust most, and all of them push games toward being well-reviewed.")

# ================================================================ TAB 4
with tab4:
    st.header("Interactive Prediction")
    st.markdown(
        "Describe a game and see the predicted chance that it will be well-reviewed (80%+ positive reviews). "
        "Features you do not set here are held at their average values from the training data.")

    means = D["means"]
    genre_feats = [f for f in features if f.startswith("genre_")]
    tag_feats = [f for f in features if f.startswith("tag_")]

    model_name = st.selectbox("Choose a model", list(MODEL_FILES), index=list(MODEL_FILES).index(best))

    left, right = st.columns(2)
    with left:
        price = st.number_input("Price (USD, 0 = free)", min_value=0.0, max_value=200.0,
                                value=9.99, step=1.0)
        year = st.slider("Release year", 2006, 2026, 2025)
        achievements = st.number_input("Number of achievements", min_value=0, max_value=1000,
                                       value=int(round(means.get("achievements", 20))))
        pub_count = st.number_input("Games the publisher has on Steam", min_value=0, max_value=5000,
                                    value=1, help="1 = a new independent studio; large publishers have hundreds")
        mac = st.checkbox("Supports Mac")
        linux = st.checkbox("Supports Linux")
    with right:
        genres = st.multiselect("Genres", [nice(g) for g in genre_feats], default=["Indie"]
                                if "genre_Indie" in genre_feats else None)
        tags = st.multiselect("Tags", [nice(t) for t in tag_feats], default=None)

    # start from the averages, then overwrite what the user set
    row = means.reindex(features).astype(float).copy()
    row["price"] = price
    row["is_free"] = 1.0 if price == 0 else 0.0
    row["release_year"] = year
    row["achievements"] = achievements
    row["publisher_game_count"] = pub_count
    row["mac"] = float(mac)
    row["linux"] = float(linux)
    for f in genre_feats + tag_feats:          # genres and tags are fully described by the user
        row[f] = 0.0
    for g in genres:
        row[f"genre_{g}"] = 1.0
    for t in tags:
        row[f"tag_{t}"] = 1.0

    X_new = pd.DataFrame([row.values], columns=features)
    prob = float(models[model_name].predict_proba(X_new)[0, 1])

    st.divider()
    c1, c2 = st.columns([1, 2])
    c1.metric("Chance of being well-reviewed", f"{prob:.0%}",
              f"{(prob - overall) * 100:+.0f} pts vs. average game")
    with c2:
        st.progress(min(max(prob, 0.0), 1.0))
        if prob >= 0.5:
            st.success(f"{model_name} predicts this game WILL be well-reviewed.")
        else:
            st.warning(f"{model_name} predicts this game will NOT reach 80% positive reviews.")
    st.caption(
        "Try adding tags such as Cute, Pixel Graphics or Great Soundtrack, or the Massively Multiplayer genre, "
        "to see how the prediction moves. Predictions are associations from past Steam games, not guarantees.")

    with st.expander("See the exact inputs sent to the model"):
        st.dataframe(X_new.T.rename(columns={0: "value"}), width="stretch")
