import os

# Must be set before `app.main` is imported (it builds a default app at import time).
os.environ["APP_ENV"] = "test"

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app

TEST_TOKEN = "t" * 40

PROD_ENV = dict(
    app_env="production",
    mongodb_uri="mongodb+srv://u:p@cluster.example.mongodb.net/",
    internal_service_token="x" * 40,
    gemini_api_key="g-key",
    llm_model="gemini-test",
    embedding_model="test-embed",
    embedding_dimension=384,
    s3_bucket_name="bucket",
    s3_access_key="ak",
    s3_secret_key="sk",
)


def make_settings(**overrides) -> Settings:
    base = {"app_env": "test", "internal_service_token": TEST_TOKEN}
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def auth_headers():
    return {"X-Internal-Service-Token": TEST_TOKEN}


@pytest.fixture
def tenant_headers(auth_headers):
    return {
        **auth_headers,
        "X-Workspace-Id": "ws_1",
        "X-Assistant-Id": "as_1",
        "X-Knowledge-Base-Id": "kb_1",
    }
