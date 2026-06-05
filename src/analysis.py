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
    sns.barplot(x='importance', y='feature', data=fi_df.head(30), hue='feature', palette='viridis', legend=False)
    plt.title('Top 30 Features Importance (CatBoost)')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')

    plt.tight_layout()

    plot_file_path = os.path.join(output_path, "feature_importance.png")
    plt.savefig(plot_file_path, dpi=300)  # Зберігає графік у якісну картинку PNG
    plt.close()  # Очищує пам'ять від графіка
    print(f"[УСПІХ] Графік важливості ознак збережено за шляхом: {plot_file_path}")

    return fi_df




