import pandas as pd
import shap


class RiskExplainer:
    def __init__(self, pipeline, feature_names: list[str]):
        self.preprocessor = pipeline.named_steps["preprocess"]
        self.model = pipeline.named_steps["model"]
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(self.model)

    def explain_one(self, df_row: pd.DataFrame, top_k: int = 3) -> list[dict]:
        X_transformed = self.preprocessor.transform(df_row)
        shap_values = self.explainer.shap_values(X_transformed).flatten()

        ranked = sorted(
            zip(self.feature_names, shap_values),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_k]

        return [
            {
                "feature": feature,
                "shap_impact": round(float(impact), 4),
                "direction": "increases_risk" if impact >= 0 else "decreases_risk",
            }
            for feature, impact in ranked
        ]