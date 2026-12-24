import pytest

from app.config.settings import ConfigurationError, Settings
from tests.conftest import PROD_ENV, make_settings


def test_defaults_and_blank_values_are_unset():
    s = Settings(_env_file=None, app_env="development", embedding_dimension="", mongodb_uri="", llm_model="")
    assert s.app_name == "RAGBOT_AI"
    assert s.mongodb_uri is None and s.embedding_dimension is None and s.llm_model is None


def test_secrets_not_in_repr():
    s = make_settings(gemini_api_key="super-secret-key")
    assert "super-secret-key" not in repr(s)
    assert "super-secret-key" not in str(s.model_dump())


def test_production_valid():
    s = Settings(_env_file=None, **PROD_ENV)
    assert s.is_production and not s.docs_enabled


@pytest.mark.parametrize("missing", ["mongodb_uri", "internal_service_token", "gemini_api_key", "s3_bucket_name", "embedding_dimension"])
def test_production_fails_closed_when_missing(missing):
    env = {k: v for k, v in PROD_ENV.items() if k != missing}
    with pytest.raises(ConfigurationError):
        Settings(_env_file=None, **env)


def test_production_rejects_short_token():
    with pytest.raises(ConfigurationError):
        Settings(_env_file=None, **{**PROD_ENV, "internal_service_token": "short"})


def test_invalid_mongo_scheme_rejected():
    with pytest.raises(ValueError):
        make_settings(mongodb_uri="http://nope")


def test_unknown_env_rejected():
    with pytest.raises(ValueError):
        Settings(_env_file=None, app_env="prod")
