import pytest

from app.config import Settings
from app.providers import create_provider


@pytest.fixture(autouse=True)
def no_real_credentials(monkeypatch, tmp_path):
    """Hide any credentials on this computer, so the tests act the same everywhere."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_PROFILE", raising=False)
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR", raising=False)
    # The SDK also looks for a saved sign-in under these folders.
    for folder in ("APPDATA", "HOME", "USERPROFILE"):
        monkeypatch.setenv(folder, str(tmp_path))


def test_mock_is_the_default():
    assert Settings(_env_file=None).llm_provider == "mock"


def test_claude_without_credentials_fails_at_startup():
    settings = Settings(_env_file=None, llm_provider="claude")
    with pytest.raises(ValueError, match="no credentials"):
        create_provider(settings)


def test_claude_with_a_key_uses_haiku():
    settings = Settings(
        _env_file=None, llm_provider="claude", anthropic_api_key="test-key"
    )
    provider = create_provider(settings)
    assert (provider.name, provider.model) == ("claude", "claude-haiku-5-5")


def test_model_without_a_price_fails_at_startup():
    settings = Settings(
        _env_file=None, llm_provider="claude", claude_model="unpriced-model"
    )
    with pytest.raises(ValueError, match="Add a price"):
        create_provider(settings)


def test_api_key_is_hidden_when_settings_are_printed():
    settings = Settings(_env_file=None, anthropic_api_key="super-secret")
    assert "super-secret" not in repr(settings)
