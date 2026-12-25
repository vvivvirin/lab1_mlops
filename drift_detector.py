import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

def ks_test_per_feature(reference: pd.DataFrame, current: pd.DataFrame):
    results = {}
    for col in reference.columns:
        stat, p_value = stats.ks_2samp(reference[col].values, current[col].values)
        results[col] = {
            "statistic": float(stat),
            "p_value": float(p_value),
            "drifted": p_value < 0.05,
        }
    return results

def build_html_report(results, feature_names, ref_df, cur_df):
    plots_html = ""
    for col in feature_names:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.hist(ref_df[col].values, bins=15, alpha=0.6, label="Reference",
                color="green", density=True)
        ax.hist(cur_df[col].values, bins=15, alpha=0.6, label="Current",
                color="red", density=True)
        ax.set_title(f"{col} — KS={results[col]['statistic']:.3f}, p={results[col]['p_value']:.4f}")
        ax.legend()
        ax.set_xlabel(col)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        img = base64.b64encode(buf.read()).decode("utf-8")
        badge = "🔴 DRIFT DETECTED" if results[col]["drifted"] else "🟢 stable"
        plots_html += f"""
        <div style="margin:20px 0;padding:15px;border:1px solid #ccc;border-radius:8px;">
            <h3>{col} — {badge}</h3>
            <p>KS statistic: <b>{results[col]['statistic']:.4f}</b> | p-value: <b>{results[col]['p_value']:.4f}</b></p>
            <img src="data:image/png;base64,{img}" style="max-width:100%;"/>
        </div>"""
    return plots_html

def detect_drift():
    print("Инициализация математического аудита стабильности признаков...\n")
    rng = np.random.default_rng(42)
    feature_names = ["f1", "f2", "f3", "f4"]

    # Reference: штатное распределение (100 строк)
    reference_data = pd.DataFrame({
        "f1": rng.normal(0.5, 0.1, 100),
        "f2": rng.normal(0.3, 0.08, 100),
        "f3": rng.normal(0.7, 0.12, 100),
        "f4": rng.normal(0.2, 0.05, 100),
    })

    # Current: сильный ковариатный сдвиг (100 строк)
    current_data = pd.DataFrame({
        "f1": rng.normal(5.0, 0.5, 100),
        "f2": rng.normal(4.0, 0.4, 100),
        "f3": rng.normal(6.0, 0.6, 100),
        "f4": rng.normal(3.5, 0.3, 100),
    })

    results = ks_test_per_feature(reference_data, current_data)
    n_features = len(feature_names)
    n_drifted = sum(1 for r in results.values() if r["drifted"])
    share = n_drifted / n_features

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Data Drift Report</title>
<style>body{{font-family:Arial;margin:30px;}}</style></head><body>
<h1>Data Drift Report (KS-test)</h1>
<p>Всего признаков: <b>{n_features}</b> | Сдрейфовавших: <b>{n_drifted}</b> | Доля: <b>{share:.2%}</b></p>
{build_html_report(results, feature_names, reference_data, current_data)}
</body></html>"""
    with open("data_drift_report.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("✅ Успех: Визуальный отчёт сохранён по пути: 'data_drift_report.html'\n")

    print(f"Всего проанализировано признаков: {n_features}")
    print(f"Количество признаков с зафиксированным дрейфом: {n_drifted}")
    print(f"Доля сдрейфовавших признаков: {share:.2%}\n")

    ALERT_THRESHOLD = 0.50
    print("Проверка контура безопасности ИИ-системы...")
    if share >= ALERT_THRESHOLD:
        print("=" * 70)
        print("!!! КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT) !!!")
        print(f"ВНИМАНИЕ: Доля дефектных фичей ({share:.2%}) превысила порог {ALERT_THRESHOLD:.2%}")
        print("Высокий риск молчаливого отказа (Silent Failure) модели в продакшене!")
        print("Рекомендация: Немедленно запустить конвейер Continuous Training.")
        print("=" * 70)
    else:
        print("✅ Контур безопасности в норме. Распределение стабильно.")

if __name__ == "__main__":
    detect_drift()