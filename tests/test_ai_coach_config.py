import unittest
from types import SimpleNamespace
from unittest.mock import patch

import ai_coach


class GeminiConfigurationTests(unittest.TestCase):
    def test_secret_precedes_environment_and_override(self) -> None:
        fake_streamlit = SimpleNamespace(
            secrets={"GEMINI_API_KEY": "secret-key"},
            session_state={"user_gemini_key": "session-key"},
        )
        with patch.object(ai_coach, "st", fake_streamlit), patch.dict(
            "os.environ", {"GEMINI_API_KEY": "environment-key"}
        ):
            self.assertEqual(ai_coach._resolve_api_key("override-key"), "secret-key")

    def test_environment_precedes_optional_override(self) -> None:
        fake_streamlit = SimpleNamespace(
            secrets={},
            session_state={"user_gemini_key": "session-key"},
        )
        with patch.object(ai_coach, "st", fake_streamlit), patch.dict(
            "os.environ", {"GEMINI_API_KEY": "environment-key"}, clear=True
        ):
            self.assertEqual(ai_coach._resolve_api_key("override-key"), "environment-key")

    def test_api_error_detail_includes_code_and_redacts_key(self) -> None:
        error = RuntimeError("request failed using api-key-value")
        error.code = 403
        error.message = "Forbidden: api-key-value"

        detail = ai_coach._gemini_error_detail(error, "api-key-value")

        self.assertIn("403", detail)
        self.assertIn("[redacted]", detail)
        self.assertNotIn("api-key-value", detail)


if __name__ == "__main__":
    unittest.main()
