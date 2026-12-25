from typing import List
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from fastapi import FastAPI
import onnxruntime as ort
import numpy as np

# Глобальная переменная — единая точка доступа к «прогретой» модели (паттерн Singleton)
onnx_session = None


# --- Этап 1.2: управление жизненным циклом (lifespan) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    global onnx_session
    # Блок STARTUP: выполняется строго ОДИН РАЗ при старте сервера
    print("Инициализация сервера: загрузка графа ONNX в оперативную память...")
    onnx_session = ort.InferenceSession("iris_model.onnx")
    print(f"Модель загружена. Имя входного тензора: '{onnx_session.get_inputs()[0].name}'")
    yield
    # Блок SHUTDOWN: выполняется строго ОДИН РАЗ при остановке сервера
    print("Остановка сервера: освобождение ресурсов памяти...")
    del onnx_session


app = FastAPI(lifespan=lifespan)


# --- Этап 1.1: контракты данных (Pydantic) ---
# Адаптация под модель из ЛР1: признаки f1-f4 (не sepal/petal из Iris)
class IrisRequestData(BaseModel):
    f1: float = Field(..., gt=0, description="Признак 1", example=0.5)
    f2: float = Field(..., gt=0, description="Признак 2", example=0.2)
    f3: float = Field(..., gt=0, description="Признак 3", example=0.8)
    f4: float = Field(..., gt=0, description="Признак 4", example=0.1)


class IrisResponseData(BaseModel):
    predicted_class: int = Field(..., description="Индекс предсказанного класса (0 или 1)")
    probabilities: List[float] = Field(..., description="Вектор вероятностей по классам")
    model_status: str = Field(..., description="Системный статус и версия инференса")


# --- Этап 1.3: синхронный эндпоинт (def, НЕ async def) ---
# FastAPI сам вынесет CPU-bound инференс в фоновый пул потоков
@app.post("/v1/predict", response_model=IrisResponseData)
def predict(data: IrisRequestData):
    # Упаковка признаков в тензор [1, 4] строго float32
    input_array = np.array([[data.f1, data.f2, data.f3, data.f4]], dtype=np.float32)

    input_name = onnx_session.get_inputs()[0].name
    raw_predictions = onnx_session.run(None, {input_name: input_array})

    predicted_class = int(raw_predictions[0][0])

    # АДАПТАЦИЯ под ONNX Runtime >= 1.14:
    # для классификаторов вероятности приходят как dict {0: 0.43, 1: 0.56},
    # а не как numpy-массив. Приводим к списку python-float (Pydantic требует float).
    probs_raw = raw_predictions[1][0]
    if isinstance(probs_raw, dict):
        probabilities = [float(probs_raw[k]) for k in sorted(probs_raw.keys())]
    else:
        probabilities = [float(x) for x in probs_raw]

    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "model_status": "iris_onnx_v1.0"
    }