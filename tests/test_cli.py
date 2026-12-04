import unittest
from unittest.mock import patch

import cli


class TestCliDispatcher(unittest.TestCase):
    @patch("rag_processor_local.main", return_value=0)
    @patch("rag_processor.main")
    def test_defaults_to_local_processor(self, mock_gemini_main, mock_local_main) -> None:
        exit_code = cli.main(["*.vtt", "-o", "out", "--export-jsonl"])
        self.assertEqual(exit_code, 0)
        mock_local_main.assert_called_once_with(["*.vtt", "-o", "out", "--export-jsonl"])
        mock_gemini_main.assert_not_called()

    @patch("rag_processor_local.main", return_value=0)
    @patch("rag_processor.main")
    def test_routes_ai_and_gemini_flags_to_gemini_processor(self, mock_gemini_main, mock_local_main) -> None:
        exit_code_ai = cli.main(["--ai", "*.vtt", "--model", "gemini-3.5-flash-lite"])
        self.assertEqual(exit_code_ai, 0)
        mock_gemini_main.assert_called_once_with(["*.vtt", "--model", "gemini-3.5-flash-lite"])
        mock_local_main.assert_not_called()

        mock_gemini_main.reset_mock()
        exit_code_gemini = cli.main(["./pasta", "--gemini", "-r"])
        self.assertEqual(exit_code_gemini, 0)
        mock_gemini_main.assert_called_once_with(["./pasta", "-r"])
        mock_local_main.assert_not_called()


if __name__ == "__main__":
    unittest.main()
