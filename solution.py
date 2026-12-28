from __future__ import annotations

import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from baseline import SETTINGS
from kairos_outreach.data import DATA_DIR, load_pairs, load_profile, load_sequences, release
from kairos_outreach.features import build
from kairos_outreach.metric import within_campaign_auc, within_campaign_auc_ci

SEED = 42
KEYS = {"pair", "person", "campaign", "split", "label"}
OUT = Path(__file__).resolve().parent / "results" / "predictions" / "solution_v2.csv"


def clean(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def read_texts(root, table):
    people = table.drop_duplicates("person")[["person", "has_profile"]]
    profiles, posts = [], []
    for person, has_profile in people.itertuples(index=False, name=None):
        if not has_profile:
            profiles.append("")
            posts.append("")
            continue
        profile = load_profile(person, root)
        profiles.append(" ".join(clean(profile.get(k)) for k in ("headline", "summary")))
        feed = json.loads((root / "posts" / f"{person}.json").read_text(encoding="utf-8"))
        own = [p for p in feed["posts"] if isinstance(p.get("author"), dict) and p["author"].get("code") == person and clean(p.get("text"))]
        own.sort(key=lambda p: float(p.get("postedDateTimestamp") or 0), reverse=True)
        posts.append(" ".join(clean(p.get("text"))[:1000] for p in own[:12]))

    index = pd.Series(np.arange(len(people)), index=people["person"])
    person_rows = table["person"].map(index).to_numpy(dtype=int)
    pairs = load_pairs(root).set_index("pair").loc[table["pair"]].reset_index(drop=True)
    leads = (pairs["lead_title"].map(clean) + " " + pairs["lead_industry"].map(clean) + " " + pairs["lead_country"].map(clean)).tolist()
    steps = load_sequences(root)
    empty = pd.Series("", index=steps.index)
    steps["message"] = steps.get("subject", empty).map(clean) + " " + steps.get("text", empty).map(clean)
    grouped = steps.groupby("pair", sort=False)["message"]
    messages = table["pair"].map(grouped.agg(" ".join)).fillna("").tolist()
    first = table["pair"].map(grouped.first()).fillna("").tolist()
    n_steps = table["pair"].map(grouped.size()).fillna(0).to_numpy()
    return profiles, posts, person_rows, pairs, leads, messages, first, n_steps

def pair_texts(root: Path, table: pd.DataFrame):
    pairs = load_pairs(root).set_index("pair").loc[table["pair"]]
    leads = (pairs["lead_title"].map(clean) + " " + pairs["lead_industry"].map(clean) + " " + pairs["lead_country"].map(clean)).tolist()
    steps = load_sequences(root)
    empty = pd.Series("", index=steps.index)
    steps["message"] = steps.get("subject", empty).map(clean) + " " + steps.get("text", empty).map(clean)
    grouped = steps.groupby("pair", sort=False)["message"]
    messages = table["pair"].map(grouped.agg(" ".join)).fillna("").tolist()
    n_steps = table["pair"].map(grouped.size()).fillna(0).to_numpy()
    return leads, messages, n_steps

def cos_rows(a, b) -> np.ndarray:
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()

def relative_percentile(values, campaigns, train_idx):
    values = np.asarray(values, dtype=float)
    campaigns = np.asarray(campaigns)
    global_ref = np.sort(values[train_idx][np.isfinite(values[train_idx])])
    output = np.full(len(values), np.nan)
    for campaign in np.unique(campaigns):
        rows = np.flatnonzero(campaigns == campaign)
        train_rows = train_idx[campaigns[train_idx] == campaign]
        ref = np.sort(values[train_rows][np.isfinite(values[train_rows])])
        if not len(ref):
            ref = global_ref
        valid = rows[np.isfinite(values[rows])]
        if len(ref) and len(valid):
            left = np.searchsorted(ref, values[valid], side="left")
            right = np.searchsorted(ref, values[valid], side="right")
            output[valid] = (left + right) / (2.0 * len(ref))
    return output

def make_features(root, table, train_idx):
    profiles, posts, person_rows, pairs, leads, messages, first, n_steps = read_texts(root, table)
    train_people = np.unique(person_rows[train_idx])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40_000, sublinear_tf=True, dtype=np.float32)
    vectorizer.fit(chain((profiles[i] for i in train_people),
                         (posts[i] for i in train_people),
                         (leads[i] for i in train_idx),
                         (messages[i] for i in train_idx)))
    profile_x = vectorizer.transform(profiles)[person_rows]
    post_x = vectorizer.transform(posts)[person_rows]
    lead_x = vectorizer.transform(leads)
    message_x = vectorizer.transform(messages)

    v1 = table[[c for c in table.columns if c not in KEYS]].copy()
    v1["message_profile_similarity"] = cos_rows(message_x, profile_x)
    v1["message_posts_similarity"] = cos_rows(message_x, post_x)
    v1["message_lead_similarity"] = cos_rows(message_x, lead_x)
    v1["message_chars"] = np.log1p([len(t) for t in messages])
    v1["planned_steps"] = n_steps
    v1["quote_count"] = [t.count("⟨QUOTE⟩") for t in messages]
    v1["recipient_org_count"] = [t.count("⟨RECIPIENT_ORG⟩") for t in messages]
    del message_x

    rich = v1.copy()
    first_x = vectorizer.transform(first)
    rich["first_profile_similarity"] = cos_rows(first_x, profile_x)
    rich["first_posts_similarity"] = cos_rows(first_x, post_x)
    rich["first_lead_similarity"] = cos_rows(first_x, lead_x)
    rich["profile_lead_similarity"] = cos_rows(profile_x, lead_x)
    rich["profile_posts_similarity"] = cos_rows(profile_x, post_x)
    rich["lead_posts_similarity"] = cos_rows(lead_x, post_x)
    rich["first_message_chars"] = np.log1p([len(t) for t in first])
    rich["first_quote"] = [int("⟨QUOTE⟩" in t) for t in first]
    rich["first_message_question"] = [int("?" in t) for t in first]
    rich["first_recipient_org"] = [int("⟨RECIPIENT_ORG⟩" in t) for t in first]
    del first_x, profile_x, post_x, lead_x

    followers = np.expm1(v1["followers_log"])
    reactions = np.expm1(v1["reactions_log_mean"])
    rich["engagement_per_follower"] = np.log1p(reactions / (followers + 1))
    rich["comments_per_reaction"] = np.log1p(v1["comments_mean"] / (reactions + 1))
    rich["own_post_share"] = v1["n_own_posts"] / v1["n_posts_with_reposts"].clip(lower=1)
    rich["posts_per_position"] = np.log1p(v1["n_own_posts"] / (v1["n_positions"] + 1))

    title = pairs["lead_title"].map(clean).str.lower()
    roles = {
        "sales": r"\b(sales|business development|account executive|revenue)\b",
        "marketing": r"\b(marketing|growth|brand|communications)\b",
        "technology": r"\b(engineer|developer|software|data|technical|technology|cto)\b",
        "product": r"\b(product|project|program)\b",
        "people": r"\b(recruiter|recruitment|talent|human resources|hr)\b",
        "finance": r"\b(finance|financial|accounting|cfo|investment)\b",
    }
    for name, pattern in roles.items():
        rich[f"role_{name}"] = title.str.contains(pattern.replace("(", "(?:"), regex=True).astype(float)

    for col in ("lead_industry", "lead_country"):
        values = pairs[col].map(clean).str.lower()
        counts = values.iloc[train_idx].value_counts()
        rich[f"{col}_frequency"] = np.log1p(values.map(counts).fillna(0))
        common = [v for v in counts.index if v][:8]
        for i, value in enumerate(common):
            rich[f"{col}_common_{i}"] = values.eq(value).astype(float)

    rank_cols = [
        "followers_log", "n_positions", "n_skills", "n_own_posts",
        "reactions_log_mean", "reactions_log_max", "comments_mean", "reposts_mean",
        "posts_per_30_days", "text_len_mean", "message_profile_similarity",
        "message_posts_similarity", "first_profile_similarity", "first_posts_similarity",
        "engagement_per_follower", "own_post_share", "profile_lead_similarity",
    ]
    for col in rank_cols:
        rich[f"campaign_percentile_{col}"] = relative_percentile(rich[col], table["campaign"], train_idx)
    rich = rich.replace([np.inf, -np.inf], np.nan)
    return v1, rich

def campaign_rank(scores, campaigns):
    frame = pd.DataFrame({"score": np.asarray(scores), "campaign": np.asarray(campaigns)})
    return frame.groupby("campaign")["score"].rank(method="average", pct=True).to_numpy()

def fit_pairwise_ranker(rich, table, train_idx):
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    x_train = imputer.fit_transform(rich.iloc[train_idx])
    scaler.fit(x_train)
    x = np.clip(scaler.transform(imputer.transform(rich)), -6, 6).astype(np.float32)

    labels = table["label"].to_numpy(dtype=int)
    campaign = table["campaign"].to_numpy()
    rng = np.random.default_rng(SEED)
    diffs, weights = [], []
    for c in np.unique(campaign[train_idx]):
        rows = train_idx[campaign[train_idx] == c]
        positives = rows[labels[rows] == 1]
        negatives = rows[labels[rows] == 0]
        if not len(positives) or not len(negatives):
            continue
        k = min(64, len(negatives))
        for pos in positives:
            sampled = rng.choice(negatives, size=k, replace=False)
            diffs.append(x[pos] - x[sampled])
            weights.extend([len(negatives) / k] * k)
    if not diffs:
        raise ValueError("No positive-negative training pairs within campaigns")

    diff = np.vstack(diffs)
    weights = np.asarray(weights, dtype=np.float64)
    assert len(weights) == len(diff), "Weights and samples mismatch"
    weights /= weights.mean()
    pair_x = np.vstack([diff, -diff])
    pair_y = np.concatenate([np.ones(len(diff)), np.zeros(len(diff))])
    model = SGDClassifier(loss="log_loss", alpha=0.003, fit_intercept=False, max_iter=1000, tol=1e-3, average=True, random_state=SEED)
    model.fit(pair_x, pair_y, sample_weight=np.tile(weights, 2))
    return model, x

def score_auc(rows, scores):
    return within_campaign_auc(rows["label"], scores, rows["campaign"])

def report(name, rows, scores):
    auc, lo, hi, n = within_campaign_auc_ci(rows["label"], scores, rows["campaign"])
    print(f"{name}: AUC {auc:.4f} [{lo:.4f}, {hi:.4f}] ({n} campaigns)")

def main():
    parser = argparse.ArgumentParser(description="Lab 2: stronger campaign-relative ranking")
    parser.add_argument("--data", default=DATA_DIR)
    parser.add_argument("--val-only", action="store_true", help="Compare candidates on val without evaluating test")
    args = parser.parse_args()
    root = release(args.data)
    table = build(root).reset_index(drop=True)
    train_idx = np.flatnonzero(table["split"].eq("train").to_numpy())
    val_idx = np.flatnonzero(table["split"].eq("val").to_numpy())
    test_idx = np.flatnonzero(table["split"].eq("test").to_numpy())
    y_train = table.iloc[train_idx]["label"].to_numpy(dtype=int)
    val, test = table.iloc[val_idx], table.iloc[test_idx]
    v1, rich = make_features(root, table, train_idx)

    m_v1 = HistGradientBoostingClassifier(**SETTINGS).fit(v1.iloc[train_idx], y_train)
    rich_settings = dict(max_iter=300, learning_rate=0.04, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=SEED)
    m_rich = HistGradientBoostingClassifier(**rich_settings).fit(rich.iloc[train_idx], y_train)
    m_bal = HistGradientBoostingClassifier(**rich_settings, class_weight="balanced").fit(rich.iloc[train_idx], y_train)
    ranker, rank_x = fit_pairwise_ranker(rich, table, train_idx)

    predictors = {
        "v1": lambda ix: m_v1.predict_proba(v1.iloc[ix])[:, 1],
        "rich": lambda ix: m_rich.predict_proba(rich.iloc[ix])[:, 1],
        "balanced": lambda ix: m_bal.predict_proba(rich.iloc[ix])[:, 1],
        "pairwise": lambda ix: ranker.decision_function(rank_x[ix]),
    }
    candidates = {
        "V1 control": {"v1": 1.0},
        "Enhanced HGB": {"rich": 1.0},
        "Balanced HGB": {"balanced": 1.0},
        "Pairwise ranker": {"pairwise": 1.0},
        "Boosting ensemble": {"v1": 0.35, "rich": 0.40, "balanced": 0.25},
        "Ranking ensemble": {"v1": 0.30, "rich": 0.35, "balanced": 0.20, "pairwise": 0.15},
    }

    def blend(weights, predictions):
        return sum(w * predictions[k] for k, w in weights.items())

    val_preds = {key: campaign_rank(predict(val_idx), val["campaign"])
                 for key, predict in predictors.items()}
    results = {}
    for name, weights in candidates.items():
        results[name] = score_auc(val, blend(weights, val_preds))
        print(f"{name:20s}: val AUC {results[name]:.4f}")
    best = max(results, key=lambda name: results[name] if np.isfinite(results[name]) else -np.inf)
    if not np.isfinite(results[best]):
        raise RuntimeError("No finite validation AUC")
    weights = candidates[best]
    val_score = blend(weights, val_preds)
    print(f"Selected by validation: {best}")
    report("val", val, val_score)
    predictions = pd.DataFrame({"pair": val["pair"].to_numpy(), "score": val_score})
    if not args.val_only:
        test_preds = {k: campaign_rank(predictors[k](test_idx), test["campaign"]) for k in weights}
        test_score = blend(weights, test_preds)
        report("test", test, test_score)
        predictions = pd.concat([predictions, pd.DataFrame({"pair": test["pair"].to_numpy(), "score": test_score})], ignore_index=True)

    if not predictions["pair"].is_unique or not np.isfinite(predictions["score"]).all():
        raise ValueError("Invalid predictions")
    out = OUT.with_name("solution_v2_val.csv") if args.val_only else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out, index=False)

if __name__ == "__main__":
    main()