from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob


class RecommendationService:
    def __init__(self, model_path: Path, data_path: Path):
        self.model_path = Path(model_path)
        self._artifact_mtime = None
        self.artifact = {}
        self._load_artifact()

        self.customers_df = pd.read_csv(data_path)
        self.customers_df["Last_Activity"] = pd.to_datetime(self.customers_df["Last_Activity"])
        self.reference_date = self.customers_df["Last_Activity"].max()
        self._refresh_user_index()

    def _load_artifact(self):
        self.artifact = joblib.load(self.model_path)
        self._artifact_mtime = self.model_path.stat().st_mtime

    def _refresh_user_index(self):
        self.user_id_to_index = {}
        if "user_ids" in self.artifact:
            self.user_id_to_index = {
                int(customer_id): i for i, customer_id in enumerate(self.artifact["user_ids"])
            }

    def _ensure_fresh_artifact(self):
        latest_mtime = self.model_path.stat().st_mtime
        if self._artifact_mtime is None or latest_mtime > self._artifact_mtime:
            self._load_artifact()
            self._refresh_user_index()

    def model_metrics(self):
        self._ensure_fresh_artifact()
        return self.artifact.get("metrics", {})

    def recommend_for_customer(self, customer_id: int, top_n: int = 5) -> list[dict]:
        self._ensure_fresh_artifact()

        if self.artifact.get("model_type") == "collaborative_filtering":
            return self._recommend_collaborative(customer_id, top_n)

        match = self.customers_df[self.customers_df["Customer_ID"] == customer_id]
        if match.empty:
            raise ValueError(f"Customer_ID {customer_id} not found")

        row = self._aggregate_customer_rows(match)
        features = self._build_features(row)

        if "service_model" in self.artifact:
            return self._recommend_direct_service(features, top_n)

        return self._recommend_legacy_two_model(features, top_n)

    def _recommend_collaborative(self, customer_id: int, top_n: int) -> list[dict]:
        if int(customer_id) not in self.user_id_to_index:
            raise ValueError(f"Customer_ID {customer_id} not found")

        user_idx = self.user_id_to_index[int(customer_id)]
        interaction_matrix = np.asarray(self.artifact["interaction_matrix"], dtype=float)
        top_k_neighbors = int(self.artifact.get("top_k_neighbors", 15))

        similarities = cosine_similarity(
            interaction_matrix[user_idx : user_idx + 1], interaction_matrix
        )[0]
        similarities[user_idx] = 0.0
        similarities = np.maximum(similarities, 0.0)

        k = min(top_k_neighbors, len(similarities))
        if k > 0:
            neighbor_idx = np.argpartition(similarities, -k)[-k:]
            mask = np.zeros_like(similarities)
            mask[neighbor_idx] = similarities[neighbor_idx]
            similarities = mask

        weighted_scores = similarities @ interaction_matrix
        denom = np.sum(np.abs(similarities))
        if denom > 1e-9:
            weighted_scores = weighted_scores / denom
        else:
            weighted_scores = interaction_matrix.mean(axis=0)

        # Category stickiness boost for user-specific primary category.
        user_primary_category = None
        if "user_primary_category_by_id" in self.artifact:
            user_primary_category = self.artifact["user_primary_category_by_id"].get(
                str(int(customer_id))
            )

        if user_primary_category:
            service_encoder = self.artifact["service_encoder"]
            service_to_category = self.artifact["service_to_category"]
            for encoded_class in range(len(weighted_scores)):
                service_name = service_encoder.inverse_transform([encoded_class])[0]
                if service_to_category[service_name] == user_primary_category:
                    weighted_scores[encoded_class] *= 1.3

        service_encoder = self.artifact["service_encoder"]
        service_to_tier = self.artifact["service_to_tier"]
        service_to_category = self.artifact["service_to_category"]

        scored = []
        for encoded_class, score in enumerate(weighted_scores):
            service_name = service_encoder.inverse_transform([encoded_class])[0]
            scored.append(
                {
                    "service": service_name,
                    "score": round(float(score), 6),
                    "tier": service_to_tier[service_name],
                    "category": service_to_category[service_name],
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_n]

    def _aggregate_customer_rows(self, rows: pd.DataFrame) -> pd.Series:
        """Aggregate multiple interaction rows for one customer."""
        rows = rows.copy()
        rows["Last_Activity"] = pd.to_datetime(rows["Last_Activity"])
        latest_idx = rows["Last_Activity"].idxmax()
        latest_row = rows.loc[latest_idx].copy()

        # Blend stable behavior from all interactions while keeping recency from latest.
        latest_row["Booking_Frequency"] = float(rows["Booking_Frequency"].mean())
        latest_row["Avg_Spending"] = float(rows["Avg_Spending"].mean())
        latest_row["Review_Text"] = " ".join(rows["Review_Text"].astype(str).tail(5).tolist())
        latest_row["Last_Activity"] = rows["Last_Activity"].max()
        return latest_row

    def _recommend_direct_service(self, features: np.ndarray, top_n: int) -> list[dict]:
        service_model = self.artifact["service_model"]
        if "service_model_rf" in self.artifact and "service_model_lr" in self.artifact:
            alpha = float(self.artifact.get("service_blend_alpha", 0.5))
            rf_proba = self.artifact["service_model_rf"].predict_proba(features)[0]
            lr_proba = self.artifact["service_model_lr"].predict_proba(features)[0]
            proba = alpha * rf_proba + (1.0 - alpha) * lr_proba
        else:
            proba = service_model.predict_proba(features)[0]

        service_encoder = self.artifact["service_encoder"]
        service_to_tier = self.artifact["service_to_tier"]
        service_to_category = self.artifact["service_to_category"]

        scored = []
        for encoded_class, score in enumerate(proba):
            service_name = service_encoder.inverse_transform([encoded_class])[0]
            scored.append(
                {
                    "service": service_name,
                    "score": round(float(score), 6),
                    "tier": service_to_tier[service_name],
                    "category": service_to_category[service_name],
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_n]

    def _recommend_legacy_two_model(self, features: np.ndarray, top_n: int) -> list[dict]:
        tier_proba = self.artifact["tier_model"].predict_proba(features)[0]
        cat_proba = self.artifact["category_model"].predict_proba(features)[0]

        tier_classes = list(self.artifact["tier_encoder"].classes_)
        cat_classes = list(self.artifact["category_encoder"].classes_)
        tier_map = {tier_classes[i]: float(tier_proba[i]) for i in range(len(tier_classes))}
        cat_map = {cat_classes[i]: float(cat_proba[i]) for i in range(len(cat_classes))}

        scored = []
        for service_name, tier, category in self.artifact["service_catalog"]:
            score = tier_map[tier] * cat_map[category]
            scored.append(
                {
                    "service": service_name,
                    "score": round(float(score), 6),
                    "tier": tier,
                    "category": category,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_n]

    def _build_features(self, row: pd.Series) -> np.ndarray:
        sentiment_score = TextBlob(str(row["Review_Text"])).sentiment.polarity
        days_since_last = (self.reference_date - row["Last_Activity"]).days

        feature_cols = self.artifact["feature_columns"]
        if set(feature_cols) == {"Booking_Frequency", "Avg_Spending", "Sentiment_Score", "Days_Since_Last"}:
            feature_map = {
                "Booking_Frequency": float(row["Booking_Frequency"]),
                "Avg_Spending": float(row["Avg_Spending"]),
                "Sentiment_Score": float(sentiment_score),
                "Days_Since_Last": float(days_since_last),
            }
            input_df = pd.DataFrame([feature_map], columns=feature_cols)
            transformed = self.artifact["feature_scaler"].transform(input_df)
            return np.array(transformed, dtype=float).reshape(1, -1)

        # Backward-compatible path for the old artifact format.
        scaled_input = pd.DataFrame(
            [{"Sentiment_Score": sentiment_score, "Days_Since_Last": days_since_last}]
        )
        scaled_extra = self.artifact["feature_scaler"].transform(scaled_input)[0]
        feature_map = {
            "Booking_Frequency": float(row["Booking_Frequency"]),
            "Avg_Spending": float(row["Avg_Spending"]),
            "Sentiment_Scaled": float(scaled_extra[0]),
            "Recency_Scaled": float(scaled_extra[1]),
        }
        feature_vector = [feature_map[col] for col in feature_cols]
        return np.array(feature_vector, dtype=float).reshape(1, -1)
