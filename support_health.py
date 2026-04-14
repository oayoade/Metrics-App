#!/usr/bin/env python3
"""CLI for support metrics analysis, executive narrative generation, and Slack delivery."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ENV_FILE = ".env"
REDACTED = "<redacted>"
SLACK_MESSAGE_CHAR_LIMIT = 38000

REQUIRED_COLUMNS = [
    "date",
    "tickets_opened",
    "tickets_closed",
    "avg_first_response_mins",
    "avg_resolution_hours",
    "csat",
    "escalations",
    "api_errors",
    "auth_errors",
    "rate_limit_errors",
]

INT_FIELDS = {
    "tickets_opened",
    "tickets_closed",
    "escalations",
    "api_errors",
    "auth_errors",
    "rate_limit_errors",
}

FLOAT_FIELDS = {
    "avg_first_response_mins",
    "avg_resolution_hours",
    "csat",
}

METRIC_SPECS = {
    "tickets_opened": {"label": "Tickets opened", "mode": "sum", "higher_is_better": False},
    "tickets_closed": {"label": "Tickets closed", "mode": "sum", "higher_is_better": True},
    "net_flow": {"label": "Net inflow", "mode": "sum", "higher_is_better": False},
    "avg_first_response_mins": {
        "label": "First response time",
        "mode": "avg",
        "higher_is_better": False,
    },
    "avg_resolution_hours": {
        "label": "Resolution time",
        "mode": "avg",
        "higher_is_better": False,
    },
    "csat": {"label": "CSAT", "mode": "avg", "higher_is_better": True},
    "escalations": {"label": "Escalations", "mode": "sum", "higher_is_better": False},
    "api_errors": {"label": "API errors", "mode": "sum", "higher_is_better": False},
    "auth_errors": {"label": "Auth errors", "mode": "sum", "higher_is_better": False},
    "rate_limit_errors": {
        "label": "Rate limit errors",
        "mode": "sum",
        "higher_is_better": False,
    },
    "total_errors": {"label": "Total platform errors", "mode": "sum", "higher_is_better": False},
}


@dataclass(frozen=True)
class DailyMetrics:
    metric_date: date
    tickets_opened: int
    tickets_closed: int
    avg_first_response_mins: float
    avg_resolution_hours: float
    csat: float
    escalations: int
    api_errors: int
    auth_errors: int
    rate_limit_errors: int


@dataclass(frozen=True)
class TrendResult:
    key: str
    label: str
    current: float
    previous: float
    delta: float
    pct_delta: float | None
    direction: str


@dataclass
class AiTokenReport:
    model: str
    streaming: bool
    tokenizer_name: str | None = None
    prompt_tokens_estimated: int | None = None
    system_tokens_estimated: int | None = None
    user_tokens_estimated: int | None = None
    actual_prompt_tokens: int | None = None
    actual_completion_tokens: int | None = None
    actual_total_tokens: int | None = None
    prompt_estimate_delta: int | None = None
    status: str = "AI usage not computed."


class HttpTraceLogger:
    def __init__(self, path: str):
        self.path = Path(path)
        if self.path.parent != Path("."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")
        self.path.write_text(f"# HTTP API trace started {timestamp}\n\n", encoding="utf-8")

    def section(self, title: str) -> None:
        self._append(f"## {title}\n")

    def log_request(
        self,
        service: str,
        method: str,
        url: str,
        headers: dict[str, Any] | None = None,
        body: Any = None,
    ) -> None:
        parts = [
            f"[{service}] REQUEST {method} {url}",
            self._format_headers(headers or {}),
            self._format_body(body),
            "",
        ]
        self._append("\n".join(parts))

    def log_response(
        self,
        service: str,
        status: int | str,
        headers: dict[str, Any] | None = None,
        body: Any = None,
    ) -> None:
        parts = [
            f"[{service}] RESPONSE {status}",
            self._format_headers(headers or {}),
            self._format_body(body),
            "",
        ]
        self._append("\n".join(parts))

    def log_error(self, service: str, message: str) -> None:
        self._append(f"[{service}] ERROR {message}\n\n")

    def log_stream_chunk(self, service: str, chunk_text: str) -> None:
        self._append(f"[{service}] STREAM_CHUNK {chunk_text}\n")

    def _append(self, text: str) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(text)

    def _format_headers(self, headers: dict[str, Any]) -> str:
        if not headers:
            return "headers: {}"
        sanitized = {
            str(key): self._redact_header_value(str(key), value)
            for key, value in headers.items()
        }
        return "headers: " + json.dumps(sanitized, indent=2, sort_keys=True)

    def _format_body(self, body: Any) -> str:
        normalized = self._normalize_body(body)
        return "body: " + normalized

    def _normalize_body(self, body: Any) -> str:
        if body is None:
            return "null"
        if isinstance(body, bytes):
            return body.decode("utf-8", errors="replace")
        if isinstance(body, (dict, list)):
            return json.dumps(self._redact_json(body), indent=2, sort_keys=True)
        return str(body)

    def _redact_json(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: REDACTED if self._looks_sensitive(key) else self._redact_json(nested)
                for key, nested in value.items()
            }
        if isinstance(value, list):
            return [self._redact_json(item) for item in value]
        return value

    def _redact_header_value(self, key: str, value: Any) -> Any:
        if self._looks_sensitive(key):
            return REDACTED
        return value

    def _looks_sensitive(self, key: str) -> bool:
        lowered = key.lower()
        return "authorization" in lowered or "api_key" in lowered or "token" in lowered


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze support metrics and send the summary to Slack."
    )
    parser.add_argument("csv_path", help="Path to the support metrics CSV file.")
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model to use for the executive explanation.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=7,
        help="Comparison window size in days for recent-vs-prior analysis.",
    )
    parser.add_argument(
        "--skip-ai",
        action="store_true",
        help="Skip the OpenAI executive explanation step.",
    )
    parser.add_argument(
        "--skip-slack",
        action="store_true",
        help="Skip sending the final analysis to Slack.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the OpenAI executive explanation to the console as it is generated.",
    )
    parser.add_argument(
        "--http-log-file",
        help="Optional path to append raw HTTP API request/response logs for OpenAI and Slack.",
    )
    args = parser.parse_args(argv)
    if args.window <= 0:
        parser.error("--window must be a positive integer.")
    return args


def load_dotenv(dotenv_path: str = ENV_FILE) -> None:
    path = Path(dotenv_path)
    if not path.exists():
        return

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{dotenv_path}:{line_number} is not a valid KEY=VALUE entry.")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if not key:
            raise ValueError(f"{dotenv_path}:{line_number} has an empty variable name.")
        os.environ.setdefault(key, value)


def load_metrics(csv_path: str) -> list[DailyMetrics]:
    path = Path(csv_path)
    if not path.exists():
        raise ValueError(f"CSV file not found: {csv_path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty or missing a header row.")
        missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

        rows: list[DailyMetrics] = []
        for row_number, row in enumerate(reader, start=2):
            rows.append(parse_row(row, row_number))

    if not rows:
        raise ValueError("CSV must contain at least one data row.")

    return sorted(rows, key=lambda item: item.metric_date)


def parse_row(row: dict[str, str], row_number: int) -> DailyMetrics:
    try:
        metric_date = datetime.strptime(row["date"], "%Y-%m-%d").date()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Row {row_number}: invalid date '{row.get('date')}'") from exc

    parsed_values: dict[str, Any] = {}
    for field in INT_FIELDS:
        raw_value = row.get(field)
        try:
            parsed_values[field] = int(raw_value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Row {row_number}: invalid integer for {field}: {raw_value}") from exc

    for field in FLOAT_FIELDS:
        raw_value = row.get(field)
        try:
            parsed_values[field] = float(raw_value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Row {row_number}: invalid number for {field}: {raw_value}") from exc

    return DailyMetrics(metric_date=metric_date, **parsed_values)


def analyze_metrics(rows: list[DailyMetrics], window: int) -> dict[str, Any]:
    overview = aggregate_rows(rows)
    latest = rows[-1]

    trend_results: list[TrendResult] = []
    recent_summary: dict[str, float] | None = None
    prior_summary: dict[str, float] | None = None

    if len(rows) >= window * 2:
        prior_rows = rows[-window * 2 : -window]
        recent_rows = rows[-window:]
        prior_summary = aggregate_rows(prior_rows)
        recent_summary = aggregate_rows(recent_rows)
        trend_results = build_trends(recent_summary, prior_summary)

    strengths, watchouts, top_drivers = bucket_signals(trend_results)

    return {
        "row_count": len(rows),
        "date_start": rows[0].metric_date,
        "date_end": rows[-1].metric_date,
        "window": window,
        "overview": overview,
        "latest": latest,
        "recent_summary": recent_summary,
        "prior_summary": prior_summary,
        "trends": trend_results,
        "strengths": strengths,
        "watchouts": watchouts,
        "top_drivers": top_drivers,
    }


def aggregate_rows(rows: list[DailyMetrics]) -> dict[str, float]:
    totals = {
        "tickets_opened": sum(item.tickets_opened for item in rows),
        "tickets_closed": sum(item.tickets_closed for item in rows),
        "avg_first_response_mins": sum(item.avg_first_response_mins for item in rows) / len(rows),
        "avg_resolution_hours": sum(item.avg_resolution_hours for item in rows) / len(rows),
        "csat": sum(item.csat for item in rows) / len(rows),
        "escalations": sum(item.escalations for item in rows),
        "api_errors": sum(item.api_errors for item in rows),
        "auth_errors": sum(item.auth_errors for item in rows),
        "rate_limit_errors": sum(item.rate_limit_errors for item in rows),
    }
    totals["net_flow"] = totals["tickets_opened"] - totals["tickets_closed"]
    totals["total_errors"] = (
        totals["api_errors"] + totals["auth_errors"] + totals["rate_limit_errors"]
    )
    return totals


def build_trends(
    recent_summary: dict[str, float], prior_summary: dict[str, float]
) -> list[TrendResult]:
    trend_keys = [
        "tickets_opened",
        "tickets_closed",
        "net_flow",
        "avg_first_response_mins",
        "avg_resolution_hours",
        "csat",
        "escalations",
        "total_errors",
        "api_errors",
        "auth_errors",
        "rate_limit_errors",
    ]
    trends: list[TrendResult] = []
    for key in trend_keys:
        current = recent_summary[key]
        previous = prior_summary[key]
        delta = current - previous
        pct_delta = None if previous == 0 else (delta / previous) * 100
        spec = METRIC_SPECS[key]
        if delta == 0:
            direction = "flat"
        else:
            moved_up = delta > 0
            improved = moved_up if spec["higher_is_better"] else not moved_up
            direction = "better" if improved else "worse"
        trends.append(
            TrendResult(
                key=key,
                label=spec["label"],
                current=current,
                previous=previous,
                delta=delta,
                pct_delta=pct_delta,
                direction=direction,
            )
        )
    return trends


def bucket_signals(
    trends: list[TrendResult],
) -> tuple[list[TrendResult], list[TrendResult], list[TrendResult]]:
    significant = [trend for trend in trends if trend.delta != 0]
    strengths = sorted(
        [trend for trend in significant if trend.direction == "better"],
        key=trend_sort_key,
        reverse=True,
    )[:3]
    watchouts = sorted(
        [trend for trend in significant if trend.direction == "worse"],
        key=trend_sort_key,
        reverse=True,
    )[:3]
    top_drivers = sorted(significant, key=trend_sort_key, reverse=True)[:3]
    return strengths, watchouts, top_drivers


def trend_sort_key(trend: TrendResult) -> float:
    return abs(trend.pct_delta) if trend.pct_delta is not None else abs(trend.delta)


def build_local_executive_text(analysis: dict[str, Any]) -> str:
    if analysis["trends"]:
        strengths = analysis["strengths"]
        watchouts = analysis["watchouts"]
        tone = "softened" if len(strengths) >= len(watchouts) else "deteriorated"
        summary_bits = []
        if watchouts:
            summary_bits.append("watchouts are " + "; ".join(describe_trend_item(item) for item in watchouts[:2]))
        if strengths:
            summary_bits.append("offsetting gains came from " + "; ".join(describe_trend_item(item) for item in strengths[:2]))
        summary_line = "Support health " + tone
        if summary_bits:
            summary_line += " as " + ". ".join(summary_bits)
        summary_line += "."
    else:
        overview = analysis["overview"]
        summary_line = (
            "Support health summary is based on the full available range because there are not "
            "enough rows for a recent-vs-prior comparison."
        )
        if overview["net_flow"] > 0:
            summary_line += " Ticket inflow exceeded closures over the period, which suggests backlog pressure."

    actions = recommend_actions(analysis)
    action_lines = "\n".join(f"- {action}" for action in actions)
    return f"Executive Summary:\n{summary_line}\n\nActions:\n{action_lines}"


def recommend_actions(analysis: dict[str, Any]) -> list[str]:
    trends: list[TrendResult] = analysis["trends"]
    actions: list[str] = []
    worsening = {trend.key for trend in trends if trend.direction == "worse"}

    if {"total_errors", "api_errors", "auth_errors", "rate_limit_errors"} & worsening:
        actions.append("Partner with engineering on the error spikes and assign owners to API, auth, and rate-limit issues.")
    if {
        "avg_first_response_mins",
        "avg_resolution_hours",
        "net_flow",
        "tickets_opened",
    } & worsening:
        actions.append("Review staffing, queue routing, and triage capacity to bring response and resolution times back down.")
    if {"csat", "escalations"} & worsening:
        actions.append("Audit escalated conversations and coach the team on the top recurring quality breakdowns.")
    if not actions:
        actions.append("Keep the current operating rhythm and monitor the same metrics for early signs of regression.")
    if len(actions) < 2:
        actions.append("Share the trend summary with team leads and confirm whether the current plan still matches demand.")
    return actions[:3]


def describe_trend_item(trend: TrendResult) -> str:
    movement = "up" if trend.delta > 0 else "down"
    return f"{trend.label.lower()} moved {movement} {format_value(abs(trend.delta), trend.key)}"


def build_prompt(analysis: dict[str, Any]) -> str:
    overview = analysis["overview"]
    latest: DailyMetrics = analysis["latest"]
    lines = [
        "You are writing for a support leadership audience.",
        "Write a concise executive-style explanation in plain text.",
        "Use this exact format:",
        "Executive Summary:",
        "<2-4 sentences>",
        "",
        "Actions:",
        "- <action 1>",
        "- <action 2>",
        "- <action 3 if needed>",
        "",
        "Focus on what changed, operational implications, and concrete next actions.",
        f"Date range: {analysis['date_start'].isoformat()} to {analysis['date_end'].isoformat()}",
        f"Rows analyzed: {analysis['row_count']}",
        (
            "Overview metrics: "
            f"opened={int(overview['tickets_opened'])}, closed={int(overview['tickets_closed'])}, "
            f"net_flow={int(overview['net_flow'])}, avg_first_response_mins={overview['avg_first_response_mins']:.1f}, "
            f"avg_resolution_hours={overview['avg_resolution_hours']:.1f}, csat={overview['csat']:.2f}, "
            f"escalations={int(overview['escalations'])}, total_errors={int(overview['total_errors'])}"
        ),
        (
            "Latest day: "
            f"{latest.metric_date.isoformat()} opened={latest.tickets_opened}, closed={latest.tickets_closed}, "
            f"first_response_mins={latest.avg_first_response_mins:.1f}, resolution_hours={latest.avg_resolution_hours:.1f}, "
            f"csat={latest.csat:.2f}, escalations={latest.escalations}, "
            f"api_errors={latest.api_errors}, auth_errors={latest.auth_errors}, rate_limit_errors={latest.rate_limit_errors}"
        ),
    ]
    if analysis["trends"]:
        lines.append(f"Recent period length: {analysis['window']} days.")
        lines.append("Recent vs prior period deltas:")
        for trend in analysis["trends"]:
            delta_text = format_delta(trend)
            lines.append(f"- {trend.label}: {delta_text} (current={format_value(trend.current, trend.key)}, previous={format_value(trend.previous, trend.key)})")
        if analysis["strengths"]:
            lines.append(
                "Strengths: " + "; ".join(describe_signal(trend) for trend in analysis["strengths"])
            )
        if analysis["watchouts"]:
            lines.append(
                "Watchouts: " + "; ".join(describe_signal(trend) for trend in analysis["watchouts"])
            )
    else:
        lines.append("No recent-vs-prior comparison is available because there are not enough rows.")

    return "\n".join(lines)


def describe_signal(trend: TrendResult) -> str:
    if trend.direction == "flat":
        verdict = "held steady"
    elif trend.direction == "better":
        verdict = "improved"
    else:
        verdict = "worsened"
    return f"{trend.label} {verdict} by {format_value(abs(trend.delta), trend.key)}"


def build_openai_messages(analysis: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You write crisp, executive-ready operational updates for support leaders.",
        },
        {"role": "user", "content": build_prompt(analysis)},
    ]


def estimate_message_tokens(messages: list[dict[str, str]], model: str) -> AiTokenReport:
    report = AiTokenReport(model=model, streaming=False)
    try:
        import tiktoken
    except ImportError:
        report.status = "tiktoken package not installed; token estimate unavailable."
        return report

    try:
        encoding = tiktoken.encoding_for_model(model)
        report.tokenizer_name = f"encoding_for_model:{model}"
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
        report.tokenizer_name = "cl100k_base (fallback)"

    system_tokens = 0
    user_tokens = 0
    for message in messages:
        token_count = len(encoding.encode(message["content"]))
        if message["role"] == "system":
            system_tokens += token_count
        elif message["role"] == "user":
            user_tokens += token_count

    report.system_tokens_estimated = system_tokens
    report.user_tokens_estimated = user_tokens
    report.prompt_tokens_estimated = system_tokens + user_tokens
    report.status = "Prompt tokens estimated with tiktoken."
    return report


def populate_usage_from_response(token_report: AiTokenReport, usage: Any) -> None:
    if usage is None:
        if token_report.prompt_tokens_estimated is not None:
            token_report.status = "Prompt tokens estimated with tiktoken; actual API usage unavailable."
        else:
            token_report.status = "Actual API usage unavailable."
        return

    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

    token_report.actual_prompt_tokens = prompt_tokens
    token_report.actual_completion_tokens = completion_tokens
    token_report.actual_total_tokens = total_tokens
    if (
        token_report.prompt_tokens_estimated is not None
        and token_report.actual_prompt_tokens is not None
    ):
        token_report.prompt_estimate_delta = (
            token_report.actual_prompt_tokens - token_report.prompt_tokens_estimated
        )
    token_report.status = "Prompt estimate and actual API usage captured."


def render_ai_token_lines(token_report: AiTokenReport) -> list[str]:
    return [
        f"- Model: {token_report.model}",
        f"- Streaming: {'on' if token_report.streaming else 'off'}",
        f"- Tokenizer: {token_report.tokenizer_name or 'unavailable'}",
        f"- Estimated prompt tokens: {format_optional_int(token_report.prompt_tokens_estimated)}",
        (
            "- Estimated message tokens: "
            f"system {format_optional_int(token_report.system_tokens_estimated)}, "
            f"user {format_optional_int(token_report.user_tokens_estimated)}"
        ),
        (
            "- Actual usage: "
            f"prompt {format_optional_int(token_report.actual_prompt_tokens)}, "
            f"completion {format_optional_int(token_report.actual_completion_tokens)}, "
            f"total {format_optional_int(token_report.actual_total_tokens)}"
        ),
        f"- Estimate delta: {format_optional_delta(token_report.prompt_estimate_delta)}",
        f"- Status: {token_report.status}",
    ]


def print_streamed_token_report(token_report: AiTokenReport, stage: str) -> None:
    print(f"Streaming AI Token Report ({stage})")
    print("-" * 34)
    for line in render_ai_token_lines(token_report):
        print(line)
    print()


def generate_executive_explanation(
    analysis: dict[str, Any],
    model: str,
    skip_ai: bool,
    stream: bool = False,
    http_logger: HttpTraceLogger | None = None,
) -> tuple[str, str, AiTokenReport]:
    token_report = AiTokenReport(model=model, streaming=stream)
    if skip_ai:
        token_report.status = "AI skipped via --skip-ai."
        if stream:
            print_streamed_token_report(token_report, "final")
        return build_local_executive_text(analysis), "AI skipped via --skip-ai.", token_report

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        token_report.status = "OPENAI_API_KEY not set; used local fallback."
        if stream:
            print_streamed_token_report(token_report, "final")
        return (
            build_local_executive_text(analysis),
            "OPENAI_API_KEY not set; used local fallback.",
            token_report,
        )

    try:
        from openai import OpenAI
        import httpx
    except ImportError:
        token_report.status = "openai package not installed; used local fallback."
        if stream:
            print_streamed_token_report(token_report, "final")
        return (
            build_local_executive_text(analysis),
            "openai package not installed; used local fallback.",
            token_report,
        )

    try:
        messages = build_openai_messages(analysis)
        token_report = estimate_message_tokens(messages, model)
        token_report.streaming = stream
        if stream:
            print_streamed_token_report(token_report, "preflight")
        request_kwargs = {
            "model": model,
            "temperature": 0.3,
            "messages": messages,
        }
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if http_logger and not stream:
            def log_openai_request(request: Any) -> None:
                body = request.content if getattr(request, "content", None) else None
                http_logger.log_request(
                    "OpenAI",
                    request.method,
                    str(request.url),
                    dict(request.headers),
                    body,
                )

            def log_openai_response(response: Any) -> None:
                response.read()
                http_logger.log_response(
                    "OpenAI",
                    response.status_code,
                    dict(response.headers),
                    response.text,
                )

            client_kwargs["http_client"] = httpx.Client(
                event_hooks={
                    "request": [log_openai_request],
                    "response": [log_openai_response],
                }
            )

        client = OpenAI(**client_kwargs)
        if stream:
            content, usage = generate_executive_explanation_non_streaming(
                client, request_kwargs, http_logger
            )
            populate_usage_from_response(token_report, usage)
            if stream:
                print_streamed_token_report(token_report, "final")
        else:
            response = client.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content
            populate_usage_from_response(token_report, getattr(response, "usage", None))
        if not content or not content.strip():
            raise ValueError("OpenAI response did not include message content.")
        if stream:
            return (
                content.strip(),
                f"Generated with OpenAI model {model} using console streaming.",
                token_report,
            )
        return content.strip(), f"Generated with OpenAI model {model}.", token_report
    except Exception as exc:  # pragma: no cover - exact API failures vary by environment
        token_report.status = f"OpenAI request failed; used local fallback ({exc})."
        if stream:
            print_streamed_token_report(token_report, "final")
        return (
            build_local_executive_text(analysis),
            f"OpenAI request failed; used local fallback ({exc}).",
            token_report,
        )


def generate_executive_explanation_non_streaming(
    client: Any, request_kwargs: dict[str, Any], http_logger: HttpTraceLogger | None = None
) -> tuple[str, Any]:
    if http_logger:
        http_logger.log_request(
            "OpenAI",
            "POST",
            "https://api.openai.com/v1/chat/completions",
            {"Authorization": "Bearer <sdk-managed>"},
            request_kwargs,
        )
    response = client.chat.completions.create(**request_kwargs)
    content = response.choices[0].message.content
    if http_logger:
        http_logger.log_response("OpenAI", "non-stream-complete", body=content)
    return content, getattr(response, "usage", None)


def extract_stream_delta(chunk: Any) -> str:
    choices = getattr(chunk, "choices", None)
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return ""
    content = getattr(delta, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = None
            if isinstance(item, dict):
                text = item.get("text")
            else:
                text = getattr(item, "text", None)
            if text:
                parts.append(text)
        return "".join(parts)
    return ""


def build_slack_message(
    analysis: dict[str, Any],
    executive_text: str,
    ai_status: str,
    token_report: AiTokenReport,
    slack_status: str | None = None,
) -> str:
    del executive_text, ai_status, token_report, slack_status
    overview = analysis["overview"]
    metrics_lines = [
        "Support Health Metrics Summary",
        f"- Range: {analysis['date_start'].isoformat()} to {analysis['date_end'].isoformat()} ({analysis['row_count']} days)",
        f"- Tickets opened vs closed: {int(overview['tickets_opened'])} vs {int(overview['tickets_closed'])} (net inflow {int(overview['net_flow'])})",
        f"- Avg first response: {overview['avg_first_response_mins']:.1f} mins",
        f"- Avg resolution: {overview['avg_resolution_hours']:.1f} hours",
        f"- CSAT: {overview['csat']:.2f}",
        f"- Escalations: {int(overview['escalations'])}",
        f"- Total errors: {int(overview['total_errors'])}",
    ]
    return trim_slack_message("\n".join(metrics_lines))


def trim_slack_message(message: str) -> str:
    if len(message) <= SLACK_MESSAGE_CHAR_LIMIT:
        return message

    sections = message.split("\n\n")
    trimmed_sections: list[str] = []
    current_length = 0
    for section in sections:
        candidate = section if not trimmed_sections else "\n\n" + section
        if current_length + len(candidate) > SLACK_MESSAGE_CHAR_LIMIT:
            break
        trimmed_sections.append(section)
        current_length += len(candidate)

    suffix = "\n\n[Report trimmed for Slack length limit.]"
    trimmed = "\n\n".join(trimmed_sections).rstrip()
    if len(trimmed) + len(suffix) <= SLACK_MESSAGE_CHAR_LIMIT:
        return trimmed + suffix
    return trimmed[: SLACK_MESSAGE_CHAR_LIMIT - len(suffix)].rstrip() + suffix


def send_slack_message(
    message: str, skip_slack: bool, http_logger: HttpTraceLogger | None = None
) -> str:
    if skip_slack:
        return "Slack send skipped via --skip-slack."

    bot_token = os.getenv("SLACK_BOT_TOKEN")
    channel_id = os.getenv("SLACK_CHANNEL_ID")
    if not bot_token or not channel_id:
        return "SLACK_BOT_TOKEN or SLACK_CHANNEL_ID not set; Slack delivery skipped."

    payload = json.dumps({"channel": channel_id, "text": message}).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {bot_token}",
    }
    if http_logger:
        http_logger.log_request(
            "Slack",
            "POST",
            "https://slack.com/api/chat.postMessage",
            headers,
            payload,
        )
    request = urllib.request.Request(
        "https://slack.com/api/chat.postMessage",
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response_body = response.read().decode("utf-8")
            status_code = getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        if http_logger:
            http_logger.log_error("Slack", f"HTTP {exc.code}")
        return f"Slack delivery failed with HTTP {exc.code}."
    except urllib.error.URLError as exc:
        if http_logger:
            http_logger.log_error("Slack", str(exc.reason))
        return f"Slack delivery failed: {exc.reason}."
    except Exception as exc:  # pragma: no cover - environment-specific
        if http_logger:
            http_logger.log_error("Slack", str(exc))
        return f"Slack delivery failed: {exc}."

    if status_code >= 400:
        if http_logger:
            http_logger.log_response("Slack", status_code, body=response_body)
        return f"Slack delivery failed with HTTP {status_code}."

    try:
        response_json = json.loads(response_body)
    except json.JSONDecodeError:
        if http_logger:
            http_logger.log_response("Slack", status_code, body=response_body)
        return "Slack delivery failed: invalid JSON response from Slack."

    if http_logger:
        response_headers = {}
        if hasattr(response, "headers") and response.headers is not None:
            response_headers = dict(response.headers)
        http_logger.log_response("Slack", status_code, response_headers, response_body)
    if not response_json.get("ok"):
        error = response_json.get("error", "unknown_error")
        return f"Slack delivery failed: {error}."
    return f"Slack delivery succeeded to channel {channel_id}."


def render_report(
    analysis: dict[str, Any],
    executive_text: str,
    ai_status: str,
    slack_status: str,
    token_report: AiTokenReport,
    include_slack_section: bool = True,
    include_executive_section: bool = True,
) -> str:
    overview = analysis["overview"]
    latest: DailyMetrics = analysis["latest"]
    sections = [
        "Support Health Summary",
        "=" * 22,
        (
            f"Date range: {analysis['date_start'].isoformat()} to {analysis['date_end'].isoformat()}  "
            f"({analysis['row_count']} rows)"
        ),
        "",
        "Overview",
        f"- Tickets opened: {int(overview['tickets_opened'])}",
        f"- Tickets closed: {int(overview['tickets_closed'])}",
        f"- Net inflow: {int(overview['net_flow'])}",
        f"- Avg first response: {overview['avg_first_response_mins']:.1f} mins",
        f"- Avg resolution: {overview['avg_resolution_hours']:.1f} hours",
        f"- Avg CSAT: {overview['csat']:.2f}",
        f"- Escalations: {int(overview['escalations'])}",
        (
            f"- Errors: total {int(overview['total_errors'])} "
            f"(api {int(overview['api_errors'])}, auth {int(overview['auth_errors'])}, "
            f"rate limit {int(overview['rate_limit_errors'])})"
        ),
        "",
        "Latest Day",
        f"- Date: {latest.metric_date.isoformat()}",
        f"- Opened/closed: {latest.tickets_opened}/{latest.tickets_closed}",
        f"- First response: {latest.avg_first_response_mins:.1f} mins",
        f"- Resolution: {latest.avg_resolution_hours:.1f} hours",
        f"- CSAT: {latest.csat:.2f}",
        f"- Escalations: {latest.escalations}",
        (
            f"- Errors: api {latest.api_errors}, auth {latest.auth_errors}, "
            f"rate limit {latest.rate_limit_errors}"
        ),
        "",
        "Trend vs Prior Period",
    ]

    if analysis["trends"]:
        for trend in analysis["trends"]:
            sections.append(f"- {trend.label}: {format_delta(trend)}")
    else:
        sections.append(
            f"- Not enough rows for a {analysis['window']}-day recent-vs-prior comparison."
        )

    sections.extend(
        [
            "",
            "Key Signals",
        ]
    )
    sections.extend(render_signal_lines("Strength", analysis["strengths"]))
    sections.extend(render_signal_lines("Watchout", analysis["watchouts"]))
    if analysis["top_drivers"]:
        sections.append(
            "- Top drivers: " + "; ".join(describe_signal(item) for item in analysis["top_drivers"])
        )
    else:
        sections.append("- Top drivers: no material movement detected.")

    if include_executive_section:
        sections.extend(
            [
                "",
                "Executive Explanation",
                executive_text.strip(),
            ]
        )
    sections.extend(["", "AI Token Report"])
    sections.extend(render_ai_token_lines(token_report))
    if include_slack_section:
        sections.extend(
            [
                "",
                "Slack Delivery",
                f"- AI status: {ai_status}",
                f"- Slack status: {slack_status}",
            ]
        )
    return "\n".join(sections)


def render_signal_lines(label: str, items: list[TrendResult]) -> list[str]:
    if not items:
        return [f"- {label}: none."]
    return [f"- {label}: {describe_signal(item)}" for item in items]


def format_delta(trend: TrendResult) -> str:
    delta_value = format_value(abs(trend.delta), trend.key)
    if trend.delta == 0:
        direction_word = "no change"
    else:
        direction_word = "up" if trend.delta > 0 else "down"

    if trend.pct_delta is None:
        pct_text = "n/a vs zero baseline"
    else:
        pct_text = f"{abs(trend.pct_delta):.1f}%"

    if direction_word == "no change":
        return f"no change (current {format_value(trend.current, trend.key)}, previous {format_value(trend.previous, trend.key)})"
    return (
        f"{direction_word} {delta_value} ({pct_text}) "
        f"[current {format_value(trend.current, trend.key)} vs previous {format_value(trend.previous, trend.key)}]"
    )


def format_value(value: float, key: str) -> str:
    if key in {
        "tickets_opened",
        "tickets_closed",
        "net_flow",
        "escalations",
        "api_errors",
        "auth_errors",
        "rate_limit_errors",
        "total_errors",
    }:
        return str(int(round(value)))
    if key == "csat":
        return f"{value:.2f}"
    return f"{value:.1f}"


def format_optional_int(value: int | None) -> str:
    return "unavailable" if value is None else str(value)


def format_optional_delta(value: int | None) -> str:
    if value is None:
        return "unavailable"
    if value == 0:
        return "0"
    sign = "+" if value > 0 else ""
    return f"{sign}{value}"


def main(argv: list[str] | None = None) -> int:
    try:
        load_dotenv()
        args = parse_args(argv)
        http_logger = HttpTraceLogger(args.http_log_file) if args.http_log_file else None
        rows = load_metrics(args.csv_path)
        analysis = analyze_metrics(rows, args.window)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    executive_text, ai_status, token_report = generate_executive_explanation(
        analysis,
        model=args.model,
        skip_ai=args.skip_ai,
        stream=args.stream,
        http_logger=http_logger,
    )
    slack_message = build_slack_message(analysis, executive_text, ai_status, token_report)
    slack_status = send_slack_message(
        slack_message, skip_slack=args.skip_slack, http_logger=http_logger
    )
    if args.stream:
        return 0
    report = render_report(
        analysis,
        executive_text,
        ai_status,
        slack_status,
        token_report,
        include_executive_section=not args.stream,
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
