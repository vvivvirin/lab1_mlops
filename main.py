import time
from typing import List
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from fastapi import FastAPI, Response
import onnxruntime as ort
import numpy as np
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST, Counter, Histogram

# === БЛОК МЕТРИК PROMETHEUS ===
PREDICTIONS_COUNTER = Counter(
    "predictions_total",
    "Суммарное количество обработанных запросов на инференс",
    labelnames=["predicted_class", "model_version"]
)

INFERENCE_LATENCY = Histogram(
    "inference_duration_seconds",
    "Время выполнения полного цикла инференса модели в секундах",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf")]
)

# === ГЛОБАЛЬНАЯ ПЕРЕМЕННАЯ SINGLETON ===
onnx_session = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global onnx_session
    print("Инициализация сервера: загрузка графа ONNX в оперативную память...")
    onnx_session = ort.InferenceSession("iris_model.onnx")
    print(f"Модель загружена. Имя входного тензора: '{onnx_session.get_inputs()[0].name}'")
    yield
    print("Остановка сервера: освобождение ресурсов памяти...")
    del onnx_session


app = FastAPI(lifespan=lifespan)


# === КОНТРАКТЫ PYDANTIC (адаптировано под f1-f4 из ЛР1) ===
class IrisRequestData(BaseModel):
    f1: float = Field(..., gt=0, description="Признак 1", example=0.5)
    f2: float = Field(..., gt=0, description="Признак 2", example=0.2)
    f3: float = Field(..., gt=0, description="Признак 3", example=0.8)
    f4: float = Field(..., gt=0, description="Признак 4", example=0.1)


class IrisResponseData(BaseModel):
    predicted_class: int = Field(..., description="Индекс предсказанного класса (0 или 1)")
    probabilities: List[float] = Field(..., description="Вектор вероятностей по классам")
    model_status: str = Field(..., description="Системный статус и версия инференса")


# === ЭНДПОИНТ ИНФЕРЕНСА ===
@app.post("/v1/predict", response_model=IrisResponseData)
def predict(data: IrisRequestData):
    start_time = time.time()  # Фиксация времени начала для Histogram
    
    input_array = np.array([[data.f1, data.f2, data.f3, data.f4]], dtype=np.float32)
    input_name = onnx_session.get_inputs()[0].name
    raw_predictions = onnx_session.run(None, {input_name: input_array})
    
    predicted_class = int(raw_predictions[0][0])
    probs_raw = raw_predictions[1][0]
    if isinstance(probs_raw, dict):
        probabilities = [float(probs_raw[k]) for k in sorted(probs_raw.keys())]
    else:
        probabilities = [float(x) for x in probs_raw]
    
    # === ИНКРЕМЕНТ СЧЁТЧИКА ===
    current_version = "iris_onnx_v1.0"
    PREDICTIONS_COUNTER.labels(
        predicted_class=str(predicted_class),
        model_version=current_version
    ).inc()
    
    # === ЗАМЕР ЗАДЕРЖКИ В ГИСТОГРАММУ ===
    duration = time.time() - start_time
    INFERENCE_LATENCY.observe(duration)
    
    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "model_status": current_version
    }


# === ТЕХНИЧЕСКИЙ ЭНДПОИНТ /metrics ===
@app.get("/metrics")
def metrics():
    metrics_data = generate_latest()
    return Response(content=metrics_data, media_type=CONTENT_TYPE_LATEST)