import csv
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import urllib.error

import support_health


HEADER = support_health.REQUIRED_COLUMNS
SAMPLE_ROWS = [
    ["2026-03-23", "162", "168", "17", "9.1", "4.6", "6", "12", "2", "1"],
    ["2026-03-24", "170", "165", "19", "9.6", "4.5", "7", "15", "1", "2"],
    ["2026-03-25", "176", "171", "21", "10.2", "4.4", "8", "19", "2", "3"],
    ["2026-03-26", "181", "174", "24", "11.4", "4.3", "9", "22", "3", "4"],
    ["2026-03-27", "188", "180", "28", "12.0", "4.2", "10", "28", "4", "5"],
    ["2026-03-28", "194", "184", "31", "13.2", "4.1", "11", "33", "5", "5"],
    ["2026-03-29", "201", "188", "35", "14.1", "4.0", "12", "38", "6", "6"],
    ["2026-03-30", "208", "192", "39", "15.0", "3.9", "14", "44", "7", "7"],
    ["2026-03-31", "212", "198", "47", "18.9", "3.6", "21", "61", "13", "12"],
    ["2026-04-01", "205", "196", "44", "17.8", "3.7", "19", "55", "12", "11"],
    ["2026-04-02", "207", "194", "43", "17.6", "3.7", "18", "53", "11", "10"],
    ["2026-04-03", "203", "193", "42", "17.2", "3.8", "18", "51", "11", "10"],
    ["2026-04-04", "204", "192", "41", "17.1", "3.8", "17", "49", "10", "9"],
    ["2026-04-05", "199", "191", "41", "16.9", "3.8", "17", "48", "10", "9"],
]


def write_csv(rows):
    temp_dir = tempfile.TemporaryDirectory()
    path = Path(temp_dir.name) / "metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return temp_dir, path


class SupportHealthTests(unittest.TestCase):
    def make_fake_tiktoken(self, fail_for_model=False):
        class FakeEncoding:
            def encode(self, text):
                return list(text)

        class FakeTikToken:
            @staticmethod
            def encoding_for_model(model):
                if fail_for_model:
                    raise KeyError(model)
                return FakeEncoding()

            @staticmethod
            def get_encoding(name):
                return FakeEncoding()

        return FakeTikToken()

    def test_analysis_builds_recent_vs_prior_trends(self):
        temp_dir, path = write_csv(SAMPLE_ROWS)
        self.addCleanup(temp_dir.cleanup)

        rows = support_health.load_metrics(str(path))
        analysis = support_health.analyze_metrics(rows, window=7)

        self.assertEqual(analysis["row_count"], 14)
        self.assertIsNotNone(analysis["recent_summary"])
        self.assertIsNotNone(analysis["prior_summary"])
        self.assertTrue(analysis["trends"])
        self.assertEqual(analysis["date_start"].isoformat(), "2026-03-23")
        self.assertEqual(analysis["date_end"].isoformat(), "2026-04-05")

    def test_main_gracefully_handles_missing_openai_and_slack_config(self):
        temp_dir, path = write_csv(SAMPLE_ROWS)
        self.addCleanup(temp_dir.cleanup)
        stdout = io.StringIO()
        stderr = io.StringIO()

        with patch.object(support_health, "load_dotenv", return_value=None):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = support_health.main([str(path)])

        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertEqual(stderr.getvalue(), "")
        self.assertIn("Executive Explanation", output)
        self.assertIn("OPENAI_API_KEY not set; used local fallback.", output)
        self.assertIn("SLACK_BOT_TOKEN or SLACK_CHANNEL_ID not set; Slack delivery skipped.", output)

    def test_main_reports_missing_columns(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "bad.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["date", "tickets_opened"])
            writer.writerow(["2026-04-01", "10"])

        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.object(support_health, "load_dotenv", return_value=None):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = support_health.main([str(path)])

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("missing required columns", stderr.getvalue().lower())

    def test_main_reports_bad_numeric_value(self):
        broken_rows = [row[:] for row in SAMPLE_ROWS]
        broken_rows[2][1] = "oops"
        temp_dir, path = write_csv(broken_rows)
        self.addCleanup(temp_dir.cleanup)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.object(support_health, "load_dotenv", return_value=None):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = support_health.main([str(path)])

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("invalid integer for tickets_opened", stderr.getvalue())

    def test_short_dataset_skips_comparison(self):
        temp_dir, path = write_csv(SAMPLE_ROWS[:10])
        self.addCleanup(temp_dir.cleanup)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.object(support_health, "load_dotenv", return_value=None):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = support_health.main([str(path), "--window", "7", "--skip-ai", "--skip-slack"])

        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertEqual(stderr.getvalue(), "")
        self.assertIn("Not enough rows for a 7-day recent-vs-prior comparison.", output)
        self.assertIn("AI skipped via --skip-ai.", output)
        self.assertIn("Slack send skipped via --skip-slack.", output)

    def test_stream_flag_streams_token_report_to_console_only(self):
        temp_dir, path = write_csv(SAMPLE_ROWS)
        self.addCleanup(temp_dir.cleanup)
        stdout = io.StringIO()
        stderr = io.StringIO()

        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="Executive Summary:\nThings improved.\n\nActions:\n- Keep going."
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=123, completion_tokens=45, total_tokens=168),
                )

        class FakeChat:
            def __init__(self):
                self.completions = FakeCompletions()

        class FakeOpenAI:
            def __init__(self, api_key):
                self.api_key = api_key
                self.chat = FakeChat()

        fake_module = SimpleNamespace(OpenAI=FakeOpenAI)
        fake_tiktoken = self.make_fake_tiktoken()
        env = os.environ.copy()
        env["OPENAI_API_KEY"] = "test-key"
        env.pop("SLACK_BOT_TOKEN", None)
        env.pop("SLACK_CHANNEL_ID", None)

        with patch.object(support_health, "load_dotenv", return_value=None):
            with patch.dict(os.environ, env, clear=True), patch.dict(
                sys.modules, {"openai": fake_module, "tiktoken": fake_tiktoken}
            ):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exit_code = support_health.main([str(path), "--stream"])

        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertEqual(stderr.getvalue(), "")
        self.assertIn("Streaming AI Token Report (preflight)", output)
        self.assertIn("Streaming AI Token Report (final)", output)
        self.assertIn("AI Token Report", output)
        self.assertIn("- Streaming: on", output)
        self.assertIn("- Actual usage: prompt 123, completion 45, total 168", output)
        self.assertNotIn("Streaming Executive Explanation", output)
        self.assertNotIn("Executive Explanation", output)
        self.assertNotIn("Support Health Summary", output)

    def test_non_stream_token_report_and_slack_message_include_usage(self):
        temp_dir, path = write_csv(SAMPLE_ROWS)
        self.addCleanup(temp_dir.cleanup)
        stdout = io.StringIO()
        stderr = io.StringIO()

        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="Executive Summary:\nStable.\n\nActions:\n- Keep watching."
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=150, completion_tokens=32, total_tokens=182),
                )

        class FakeChat:
            def __init__(self):
                self.completions = FakeCompletions()

        class FakeOpenAI:
            def __init__(self, api_key, http_client=None):
                self.api_key = api_key
                self.http_client = http_client
                self.chat = FakeChat()

        class FakeSlackResponse:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b'{"ok": true, "ts": "123.456"}'

        fake_module = SimpleNamespace(OpenAI=FakeOpenAI)
        fake_tiktoken = self.make_fake_tiktoken()
        env = {
            "OPENAI_API_KEY": "test-key",
            "SLACK_BOT_TOKEN": "xoxb-test-secret",
            "SLACK_CHANNEL_ID": "C123456",
        }

        with patch.object(support_health, "load_dotenv", return_value=None):
            with patch.dict(os.environ, env, clear=True), patch.dict(
                sys.modules, {"openai": fake_module, "tiktoken": fake_tiktoken}
            ):
                with patch("urllib.request.urlopen", return_value=FakeSlackResponse()) as mock_urlopen:
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        exit_code = support_health.main([str(path)])

        self.assertEqual(exit_code, 0)
        self.assertEqual(stderr.getvalue(), "")
        output = stdout.getvalue()
        self.assertIn("AI Token Report", output)
        self.assertIn("- Actual usage: prompt 150, completion 32, total 182", output)
        sent_payload = mock_urlopen.call_args[0][0].data.decode("utf-8")
        self.assertIn("Support Health Metrics Summary", sent_payload)
        self.assertIn("Tickets opened vs closed", sent_payload)
        self.assertNotIn("AI Token Report", sent_payload)
        self.assertNotIn("Executive Explanation", sent_payload)

    def test_unknown_model_uses_tiktoken_fallback(self):
        messages = [{"role": "system", "content": "hi"}, {"role": "user", "content": "hello"}]
        fake_tiktoken = self.make_fake_tiktoken(fail_for_model=True)

        with patch.dict(sys.modules, {"tiktoken": fake_tiktoken}):
            report = support_health.estimate_message_tokens(messages, "future-model")

        self.assertEqual(report.tokenizer_name, "cl100k_base (fallback)")
        self.assertEqual(report.prompt_tokens_estimated, 7)

    def test_http_log_file_records_non_stream_openai_call_for_token_streaming(self):
        temp_dir, path = write_csv(SAMPLE_ROWS)
        self.addCleanup(temp_dir.cleanup)
        log_path = Path(temp_dir.name) / "http.log"
        stdout = io.StringIO()
        stderr = io.StringIO()

        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Executive Summary"))],
                    usage=SimpleNamespace(prompt_tokens=88, completion_tokens=10, total_tokens=98),
                )

        class FakeChat:
            def __init__(self):
                self.completions = FakeCompletions()

        class FakeOpenAI:
            def __init__(self, api_key, http_client=None):
                self.api_key = api_key
                self.http_client = http_client
                self.chat = FakeChat()

        fake_module = SimpleNamespace(OpenAI=FakeOpenAI)
        fake_tiktoken = self.make_fake_tiktoken()
        env = {"OPENAI_API_KEY": "test-key"}

        with patch.object(support_health, "load_dotenv", return_value=None):
            with patch.dict(os.environ, env, clear=True), patch.dict(
                sys.modules, {"openai": fake_module, "tiktoken": fake_tiktoken}
            ):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exit_code = support_health.main([str(path), "--stream", "--skip-slack", "--http-log-file", str(log_path)])

        self.assertEqual(exit_code, 0)
        self.assertEqual(stderr.getvalue(), "")
        log_text = log_path.read_text(encoding="utf-8")
        self.assertIn("[OpenAI] REQUEST POST https://api.openai.com/v1/chat/completions", log_text)
        self.assertIn("[OpenAI] RESPONSE non-stream-complete", log_text)
        self.assertNotIn("[OpenAI] STREAM_CHUNK", log_text)
        self.assertNotIn('"stream": true', log_text)

    def test_http_log_file_records_slack_request_and_response(self):
        temp_dir, path = write_csv(SAMPLE_ROWS)
        self.addCleanup(temp_dir.cleanup)
        log_path = Path(temp_dir.name) / "http.log"
        stdout = io.StringIO()
        stderr = io.StringIO()

        class FakeSlackResponse:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b'{"ok": true, "ts": "123.456"}'

        env = {
            "SLACK_BOT_TOKEN": "xoxb-test-secret",
            "SLACK_CHANNEL_ID": "C123456",
        }

        with patch.object(support_health, "load_dotenv", return_value=None):
            with patch.dict(os.environ, env, clear=True):
                with patch("urllib.request.urlopen", return_value=FakeSlackResponse()):
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        exit_code = support_health.main([str(path), "--skip-ai", "--http-log-file", str(log_path)])

        self.assertEqual(exit_code, 0)
        self.assertEqual(stderr.getvalue(), "")
        log_text = log_path.read_text(encoding="utf-8")
        self.assertIn("[Slack] REQUEST POST https://slack.com/api/chat.postMessage", log_text)
        self.assertIn('"Authorization": "<redacted>"', log_text)
        self.assertIn("[Slack] RESPONSE 200", log_text)
        self.assertIn('"ok": true', log_text)

    def test_trim_slack_message_preserves_suffix(self):
        long_message = ("Overview\n\n" + ("x" * 39000)).strip()
        trimmed = support_health.trim_slack_message(long_message)
        self.assertLessEqual(len(trimmed), support_health.SLACK_MESSAGE_CHAR_LIMIT)
        self.assertTrue(trimmed.endswith("[Report trimmed for Slack length limit.]"))


if __name__ == "__main__":
    unittest.main()
