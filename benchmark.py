import time
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",   # ✅ полный адрес (в методичке обрезан)
    api_key="ollama_local_secret"
)

def run_benchmark(prompt_text: str):
    """Функция профилирования временных характеристик инференса LLM"""
    print("--- ЗАПУСК ПРОФИЛИРОВАНИЯ ---")
    print(f"Длина входного промпта: {len(prompt_text)} символов.")
    start_time = time.time()  # Точка T0
    stream = client.chat.completions.create(
        model="mlops-bot",
        messages=[{"role": "user", "content": prompt_text}],
        stream=True
    )
    ttft = None        # время до прилета первого слова
    token_count = 0    # счетчик выданных токенов
    for chunk in stream:
        text_delta = chunk.choices[0].delta.content
        if text_delta:
            if ttft is None:
                ttft = time.time() - start_time
            token_count += 1
    end_time = time.time()
    total_duration = end_time - start_time
    # Чистая длительность фазы Decoding (исключая Prefill) — формула восстановлена
    decoding_duration = total_duration - (ttft if ttft is not None else 0)
    tokens_per_second = token_count / decoding_duration if decoding_duration > 0 else 0
    print(f"Метрика TTFT (Время до первого токена): {ttft:.4f} сек.")
    print(f"Общее время генерации всего ответа: {total_duration:.2f} сек.")
    print(f"Всего сгенерировано выходных токенов: {token_count}")
    print(f"Чистая скорость генерации: {tokens_per_second:.2f} токенов/сек.")
    print("-" * 45 + "\n")
    return ttft, tokens_per_second

if __name__ == "__main__":
    prompt_short = "Привет! Назови три главных преимущества MLOps одной строкой."
    prompt_medium = (
        "Опиши подробно, как функционирует Feature Store в Enterprise системах, "
        "используя следующие ключевые понятия: " + "Feast, Redis, ClickHouse, Registry, Materialization, Online Store. " * 30
    )
    prompt_long = (
        "Проанализируй следующий длинный фрагмент технической документации, "
        "выдели ключевые архитектурные уязвимости и сформируй рекомендации: " +
        "Конвейер автоматизации сборки данных Continuous Training. "
        "Мониторинг инференса и детектирование Data Drift с помощью Evidently AI и Prometheus. "
        "Защита API, алгоритмы ограничения частоты запросов Token Bucket и JWT-аутентификация. " * 300
    )
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 1: ТЕСТИРОВАНИЕ МИНИМАЛЬНОГО КОНТЕКСТА")
    print("=" * 60)
    run_benchmark(prompt_short)
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 2: ТЕСТИРОВАНИЕ СРЕДНЕГО КОНТЕКСТА")
    print("=" * 60)
    run_benchmark(prompt_medium)
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 3: СТРЕСС-ТЕСТ (МАКСИМАЛЬНЫЙ ТЯЖЕЛЫЙ КОНТЕКСТ)")
    print("=" * 60)
    run_benchmark(prompt_long)
    print("Серия стресс-тестирования производительности успешно завершена.")