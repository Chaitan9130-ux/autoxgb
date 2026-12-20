"""Tests for NotificationService channel validation and timestamp handling."""

import json
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from autoxgb.mlops.notifications import NotificationService


def test_unknown_channel_is_rejected_at_construction():
    with pytest.raises(ValueError, match="'Slack'.*slack"):
        NotificationService(enabled_channels=["Slack"], use_narrative=False)


def test_all_supported_channels_construct_without_error():
    service = NotificationService(
        enabled_channels=["email", "slack", "webhook", "file"],
        use_narrative=False,
    )
    assert service.enabled_channels == ["email", "slack", "webhook", "file"]


def test_default_channel_is_file():
    service = NotificationService(use_narrative=False)
    assert service.enabled_channels == ["file"]


def test_custom_alert_uses_explicit_timestamp_in_history_and_file(tmp_path):
    replay_ts = datetime(2024, 3, 1, 9, 30)
    service = NotificationService(
        enabled_channels=["file"],
        config={"file": {"log_dir": str(tmp_path)}},
        use_narrative=False,
    )

    results = service.send_custom_alert("replay", "x", timestamp=replay_ts)

    assert results == {"file": True}
    assert service.notification_history[-1]["timestamp"] == replay_ts

    log_file = tmp_path / "notifications_20240301.log"
    assert log_file.exists()
    entry = json.loads(log_file.read_text().strip())
    assert entry["timestamp"].startswith("2024-03-01T09:30")


def test_custom_alert_without_timestamp_defaults_to_now(tmp_path):
    service = NotificationService(
        enabled_channels=["file"],
        config={"file": {"log_dir": str(tmp_path)}},
        use_narrative=False,
    )

    before = datetime.now()
    service.send_custom_alert("now", "body")
    after = datetime.now()

    recorded = service.notification_history[-1]["timestamp"]
    assert before - timedelta(seconds=1) <= recorded <= after + timedelta(seconds=1)


def test_all_send_methods_propagate_timestamp(tmp_path):
    replay_ts = datetime(2024, 3, 1, 9, 30)
    service = NotificationService(
        enabled_channels=["file", "webhook", "slack"],
        config={
            "file": {"log_dir": str(tmp_path)},
            "webhook": {"url": "https://example.com/hook"},
            "slack": {"webhook_url": "https://hooks.slack.com/services/T/B/X"},
        },
        use_narrative=False,
    )

    mock_resp = MagicMock(status_code=200)
    with patch("autoxgb.mlops.notifications.requests.post", return_value=mock_resp) as mock_post:
        service.send_drift_alert(0.4, ["f1"], timestamp=replay_ts)
        service.send_performance_alert(
            [{"metric": "rmse", "baseline": 0.5, "current": 0.8, "change_pct": 60.0}],
            timestamp=replay_ts,
        )
        service.send_retraining_notification("success", timestamp=replay_ts)

    assert len(service.notification_history) == 3
    assert all(rec["timestamp"] == replay_ts for rec in service.notification_history)

    # Verify webhook and slack payloads used replay_ts
    payloads = [call.kwargs["json"] for call in mock_post.call_args_list]
    slack_payloads = [p for p in payloads if "attachments" in p]
    webhook_payloads = [p for p in payloads if "alert_type" in p]
    assert all(p["attachments"][0]["ts"] == int(replay_ts.timestamp()) for p in slack_payloads)
    assert all(p["timestamp"] == replay_ts.isoformat() for p in webhook_payloads)
