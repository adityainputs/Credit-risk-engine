import uuid

import pytest
from fastapi.testclient import TestClient

from src.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


HIGH_RISK_PAYLOAD = {
    "person_age": 24,
    "person_income": 32000,
    "person_home_ownership": "RENT",
    "person_emp_length": None,
    "loan_intent": "MEDICAL",
    "loan_grade": "D",
    "loan_amnt": 15000,
    "loan_int_rate": 16.2,
    "cb_person_default_on_file": "Y",
    "cb_person_cred_hist_length": 3,
}

LOW_RISK_PAYLOAD = {
    "person_age": 38,
    "person_income": 120000,
    "person_home_ownership": "MORTGAGE",
    "person_emp_length": 10.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "A",
    "loan_amnt": 6000,
    "loan_int_rate": 7.5,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 12,
}


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["threshold"] == 0.35


def test_predict_high_risk_applicant(client: TestClient):
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["decision"] == "REVIEW_OR_REJECT"
    assert data["risk_tier"] == "HIGH"
    assert 0.35 <= data["default_probability"] <= 1.0
    assert len(data["top_risk_drivers"]) == 3
    assert data["latency_ms"] > 0


def test_predict_low_risk_applicant(client: TestClient):
    response = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["decision"] == "APPROVE"
    assert data["default_probability"] < 0.35
    assert len(data["top_risk_drivers"]) == 3


def test_predict_rejects_impossible_age(client: TestClient):
    bad_payload = {**HIGH_RISK_PAYLOAD, "person_age": 144}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_employment_exceeding_age(client: TestClient):
    # Violates business rule: person_emp_length <= person_age - 14
    bad_payload = {**LOW_RISK_PAYLOAD, "person_age": 22, "person_emp_length": 15.0}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_feedback_roundtrip_and_missing_id(client: TestClient):
    health = client.get("/health").json()
    if not health.get("db_connected"):
        pytest.skip("PostgreSQL not connected; skipping DB feedback roundtrip test.")

    # 1. Create a real prediction row in Postgres
    pred_resp = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert pred_resp.status_code == 200
    request_id = pred_resp.json()["request_id"]

    # 2. Record feedback against that real request_id
    fb_resp = client.post(
        "/feedback",
        json={
            "request_id": request_id,
            "actual_default": 1,
            "notes": "Automated pytest verification",
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["status"] == "recorded"

    # 3. Verify an unknown UUID returns 404
    fake_resp = client.post(
        "/feedback",
        json={"request_id": str(uuid.uuid4()), "actual_default": 0},
    )
    assert fake_resp.status_code == 404