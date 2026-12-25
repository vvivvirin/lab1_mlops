import time
import requests

API_URL = "http://127.0.0.1:8000/v1/predict"

# Валидные признаки для модели ЛР1 (f1-f4, все > 0)
payload = {
    "f1": 0.5, "f2": 0.2, "f3": 0.8, "f4": 0.1
}

def send_request():
    start_time = time.time()
    response = requests.post(API_URL, json=payload)
    latency = (time.time() - start_time) * 1000

    if response.status_code == 200:
        data = response.json()
        print(f"[УСПЕХ] Статус: {response.status_code} | Задержка: {latency:.2f} мс")
        print(f" Класс: {data['predicted_class']} | Статус: {data['model_status']}\n")
    else:
        print(f"[ОШИБКА] Статус: {response.status_code} | Ответ: {response.text}\n")

if __name__ == "__main__":
    print("Старт автоматического тестирования ИИ-микросервиса...\n")
    for i in range(5):
        print(f"Отправка запроса №{i+1}...")
        send_request()
        time.sleep(0.5)