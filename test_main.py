import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture
def client():
    # Инициализируем TestClient внутри контекстного менеджера lifespan
    with TestClient(app) as test_client:
        yield test_client


def test_predict_success(client):
    # АДАПТАЦИЯ: признаки f1-f4 под модель ЛР1 (не sepal/petal из Iris)
    valid_payload = {
        "f1": 0.5, "f2": 0.2, "f3": 0.8, "f4": 0.1
    }
    response = client.post("/v1/predict", json=valid_payload)
    
    # Проверяем успешный статус-код
    assert response.status_code == 200
    
    # Парсим тело ответа
    response_json = response.json()
    
    # Проверяем наличие всех обязательных полей контракта
    assert "predicted_class" in response_json
    assert "probabilities" in response_json
    assert "model_status" in response_json
    
    # Верифицируем типы данных
    assert isinstance(response_json["predicted_class"], int)
    assert isinstance(response_json["probabilities"], list)
    
    # АДАПТАЦИЯ: модель бинарная (2 класса), не 3 как в Iris
    assert len(response_json["probabilities"]) == 2
    assert response_json["model_status"] == "iris_onnx_v1.0"


def test_predict_negative_value_error(client):
    # Негативный тест: отрицательное значение признака (блокируется gt=0)
    invalid_payload = {
        "f1": -5.0, "f2": 0.2, "f3": 0.8, "f4": 0.1
    }
    response = client.post("/v1/predict", json=invalid_payload)
    
    # Утверждаем, что сервер вернул ошибку валидации 422
    assert response.status_code == 422
    assert "Input should be greater than 0" in response.text


def test_predict_type_error(client):
    # Негативный тест: строка вместо числа
    invalid_payload = {
        "f1": 0.5, "f2": 0.2, "f3": 0.8, "f4": "string_data"
    }
    response = client.post("/v1/predict", json=invalid_payload)
    
    assert response.status_code == 422
    assert "unable to parse string as a number" in response.text


def test_predict_empty_payload_error(client):
    # Негативный тест: пустой JSON
    response = client.post("/v1/predict", json={})
    
    assert response.status_code == 422
    assert "Field required" in response.text