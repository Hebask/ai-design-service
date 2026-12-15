import pytest
from fastapi.testclient import TestClient

from app.main import app, settings


@pytest.mark.parametrize("token", ["", "test-only-placeholder"])
def test_diagnostics_report_presence_without_credential_material(
    monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    monkeypatch.setattr(settings, "hf_token", token)

    with TestClient(app) as client:
        response = client.get("/debug/env")

    assert response.status_code == 200
    assert response.json() == {
        "hf_token_present": bool(token),
        "hf_model": settings.hf_sdxl_model,
        "ollama_model": settings.ollama_model,
    }
