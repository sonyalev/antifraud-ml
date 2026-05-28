import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import shap


def analyze_feature_importance(model, feature_names, output_path="reports/"):
    """
    Аналіз та візуалізація важливості ознак моделі
    """
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    importances = model.get_feature_importance()

    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)

    print("\n ТОП-10 НАЙВАЖЛИВІШИХ ОЗНАК:")
    print(fi_df.head(10).to_string(index=False))

    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature', data=fi_df.head(20), hue='feature', palette='viridis', legend=False)
    plt.title('Top 20 Features Importance (CatBoost)')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')

    plt.tight_layout()

    return fi_df




