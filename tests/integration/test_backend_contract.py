import pytest

from app.services.backend_client import BackendClient
from tests.conftest import TEST_TOKEN, make_settings
from tests.fixtures.mock_backend import mock_backend_transport


def test_backend_client_sends_internal_token_against_mock_backend():
    client = BackendClient(make_settings(), transport=mock_backend_transport(TEST_TOKEN))
    assert client.post_job_status("job1", "completed") == {"ok": True}


def test_backend_rejects_wrong_token():
    import httpx
    client = BackendClient(make_settings(internal_service_token="z" * 40), transport=mock_backend_transport(TEST_TOKEN))
    with pytest.raises(httpx.HTTPStatusError):
        client.post_job_status("job1", "completed")
