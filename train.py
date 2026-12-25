import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

# Подключение к серверу MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("iris_classification_experiment")

def main():
    # Читаем датасет, версионированный в DVC (связка DVC + MLflow)
    df = pd.read_csv("data/dataset.csv")
    X = df.drop('target', axis=1).values
    y = df['target'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3 конфигурации гиперпараметров — дадут разные метрики (шумный датасет)
    configs = [
        {"n_estimators": 50, "max_depth": 5, "run_name": "Run_1_Default"},
        {"n_estimators": 10, "max_depth": 2, "run_name": "Run_2_Small"},
        {"n_estimators": 150, "max_depth": 15, "run_name": "Run_3_Large"}
    ]

    for cfg in configs:
        with mlflow.start_run(run_name=cfg["run_name"]):
            # Логирование параметров (Backend Store)
            mlflow.log_param("n_estimators", cfg["n_estimators"])
            mlflow.log_param("max_depth", cfg["max_depth"])
            mlflow.log_param("dataset_version", "v2.0")

            # Обучение
            model = RandomForestClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                random_state=42
            )
            model.fit(X_train, y_train)

            # Метрики
            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average='macro')
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_score", f1)

            # Симуляция метрик по эпохам (для графика сходимости)
            for epoch in range(1, 6):
                fake_loss = 0.5 / epoch
                mlflow.log_metric("train_loss", fake_loss, step=epoch)

            # Артефакт: график важности признаков (Artifact Store)
            os.makedirs("plots", exist_ok=True)
            plt.figure(figsize=(5, 5))
            plt.title("Feature Importances")
            plt.bar(range(X.shape[1]), model.feature_importances_)
            plt.savefig("plots/feature_importance.png")
            plt.close()
            mlflow.log_artifact("plots/feature_importance.png")

            # Сохранение модели (MLflow 3.x: параметр name вместо artifact_path)
            mlflow.sklearn.log_model(
    model,
    name="random_forest_model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

            print(f"✅ {cfg['run_name']} завершён. Accuracy: {acc:.4f}, F1: {f1:.4f}")

if __name__ == "__main__":
    main()