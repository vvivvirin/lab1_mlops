from locust import HttpUser, task, between
import random

class IrisInferenceUser(HttpUser):
    wait_time = between(0.1, 0.5)  # Пауза между запросами 0.1–0.5 сек
    
    @task
    def predict(self):
        # АДАПТАЦИЯ: признаки f1-f4 под модель ЛР1 (не sepal/petal из Iris)
        payload = {
            "f1": round(random.uniform(0.1, 0.9), 2),
            "f2": round(random.uniform(0.1, 0.9), 2),
            "f3": round(random.uniform(0.1, 0.9), 2),
            "f4": round(random.uniform(0.1, 0.9), 2)
        }
        self.client.post("/v1/predict", json=payload, name="/v1/predict")