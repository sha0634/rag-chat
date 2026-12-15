import pytest
from streamlit.testing.v1 import AppTest

from rag import config


@pytest.mark.slow
def test_app_boots(indexed):
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.radio[0].options == ["Claude (API)", "Ollama (local, free)"]
