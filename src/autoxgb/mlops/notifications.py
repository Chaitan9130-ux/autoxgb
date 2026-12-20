"""Notification system for MLOps alerts.

This module provides notification capabilities for:
- Drift detection alerts
- Performance degradation alerts
- Retraining completion notifications
- Custom alerts

Supports multiple channels:
- Email
- Slack
- Webhook
- File logging
"""

import json
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from autoxgb.narrative.generator import LLMNarrativeGenerator


class NotificationService:
    """Send notifications for MLOps events.

    Supports multiple notification channels with configurable formatting.

    Args:
        enabled_channels: List of enabled channels ("email", "slack", "webhook", "file")
        config: Configuration for each channel

    Example:
        >>> notifier = NotificationService(
        ...     enabled_channels=["email", "file"],
        ...     config={
        ...         "email": {
        ...             "smtp_host": "smtp.gmail.com",
        ...             "smtp_port": 587,
        ...             "from_addr": "alerts@example.com",
        ...             "to_addrs": ["team@example.com"],
        ...         },
        ...         "file": {"log_dir": "./logs"}
        ...     }
        ... )
        >>> notifier.send_drift_alert(drift_score=0.45, drifted_features=["age", "income"])
    """

    def __init__(
        self,
        enabled_channels: Optional[List[str]] = None,
        config: Optional[Dict[str, Dict[str, Any]]] = None,
        use_narrative: bool = True,
    ):
        channels = enabled_channels or ["file"]
        supported = {"email", "slack", "webhook", "file"}
        for channel in channels:
            if channel not in supported:
                raise ValueError(
                    f"Unknown notification channel {channel!r}. "
                    f"Expected one of: {', '.join(sorted(supported))}"
                )
        self.enabled_channels = channels
        self.config = config or {}
        self.use_narrative = use_narrative

        # Notification history
        self.notification_history: List[Dict[str, Any]] = []

        # Initialize narrative generator
        self.narrative_generator: Optional[LLMNarrativeGenerator]
        if use_narrative:
            self.narrative_generator = LLMNarrativeGenerator()
        else:
            self.narrative_generator = None

    def send_drift_alert(
        self,
        drift_score: float,
        drifted_features: List[str],
        timestamp: Optional[datetime] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, bool]:
        """Send drift detection alert.

        Args:
            drift_score: Overall drift score
            drifted_features: List of features with detected drift
            timestamp: Alert timestamp
            additional_info: Additional context information

        Returns:
            Dictionary of channel: success status
        """
        if timestamp is None:
            timestamp = datetime.now()

        # Generate narrative if enabled
        if self.use_narrative and self.narrative_generator:
            drift_report = {
                "overall_drift": True,
                "drift_score": drift_score,
                "drifted_features": drifted_features,
            }
            # Determine severity
            if drift_score > 0.5:
                severity_level = "high"
            elif drift_score > 0.3:
                severity_level = "moderate"
            else:
                severity_level = "low"

            narrative = self.narrative_generator.generate_drift_narrative(
                drift_report, severity=severity_level
            )
            message = f"{narrative}\n\n---\n\n{self._format_drift_message(drift_score, drifted_features, timestamp, additional_info)}"
        else:
            message = self._format_drift_message(
                drift_score, drifted_features, timestamp, additional_info
            )

        return self._send_notification(
            subject="⚠️ Data Drift Detected",
            message=message,
            alert_type="drift",
            severity="warning",
            timestamp=timestamp,
        )

    def send_performance_alert(
        self,
        degraded_metrics: List[Dict[str, Any]],
        timestamp: Optional[datetime] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, bool]:
        """Send performance degradation alert.

        Args:
            degraded_metrics: List of degraded metric information
            timestamp: Alert timestamp
            additional_info: Additional context information

        Returns:
            Dictionary of channel: success status
        """
        if timestamp is None:
            timestamp = datetime.now()

        message = self._format_performance_message(degraded_metrics, timestamp, additional_info)

        return self._send_notification(
            subject="⚠️ Model Performance Degradation Detected",
            message=message,
            alert_type="performance",
            severity="warning",
            timestamp=timestamp,
        )

    def send_retraining_notification(
        self,
        status: str,
        metrics: Optional[Dict[str, float]] = None,
        training_duration: Optional[float] = None,
        timestamp: Optional[datetime] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, bool]:
        """Send retraining completion notification.

        Args:
            status: "success" or "failed"
            metrics: Performance metrics of retrained model
            training_duration: Training duration in seconds
            timestamp: Notification timestamp
            additional_info: Additional context information

        Returns:
            Dictionary of channel: success status
        """
        if timestamp is None:
            timestamp = datetime.now()

        message = self._format_retraining_message(
            status, metrics, training_duration, timestamp, additional_info
        )

        severity = "info" if status == "success" else "error"
        emoji = "✅" if status == "success" else "❌"

        return self._send_notification(
            subject=f"{emoji} Model Retraining {status.upper()}",
            message=message,
            alert_type="retraining",
            severity=severity,
            timestamp=timestamp,
        )

    def send_custom_alert(
        self,
        subject: str,
        message: str,
        severity: str = "info",
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, bool]:
        """Send custom alert.

        Args:
            subject: Alert subject line
            message: Alert message body
            severity: Alert severity ("info", "warning", "error")
            timestamp: Alert timestamp

        Returns:
            Dictionary of channel: success status
        """
        if timestamp is None:
            timestamp = datetime.now()

        return self._send_notification(
            subject=subject,
            message=message,
            alert_type="custom",
            severity=severity,
            timestamp=timestamp,
        )

    def _send_notification(
        self,
        subject: str,
        message: str,
        alert_type: str,
        severity: str,
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, bool]:
        """Send notification through all enabled channels.

        Args:
            subject: Notification subject
            message: Notification message
            alert_type: Type of alert
            severity: Alert severity level
            timestamp: Alert timestamp (defaults to current time)

        Returns:
            Dictionary mapping channel to success status
        """
        if timestamp is None:
            timestamp = datetime.now()

        results = {}

        # Record notification
        record: Dict[str, Any] = {
            "timestamp": timestamp,
            "subject": subject,
            "message": message,
            "alert_type": alert_type,
            "severity": severity,
            "channels": [],
        }

        # Send through each channel
        for channel in self.enabled_channels:
            try:
                if channel == "email":
                    success = self._send_email(subject, message)
                elif channel == "slack":
                    success = self._send_slack(subject, message, severity, timestamp=timestamp)
                elif channel == "webhook":
                    success = self._send_webhook(
                        subject, message, alert_type, severity, timestamp=timestamp
                    )
                elif channel == "file":
                    success = self._log_to_file(
                        subject, message, alert_type, severity, timestamp=timestamp
                    )
                else:
                    success = False

                results[channel] = success
                if success:
                    record["channels"].append(channel)

            except Exception as e:
                results[channel] = False
                record[f"{channel}_error"] = str(e)

        self.notification_history.append(record)
        return results

    def _send_email(self, subject: str, message: str) -> bool:
        """Send email notification."""
        if "email" not in self.config:
            return False

        config = self.config["email"]

        try:
            msg = MIMEMultipart()
            msg["From"] = config["from_addr"]
            msg["To"] = ", ".join(config["to_addrs"])
            msg["Subject"] = subject

            msg.attach(MIMEText(message, "plain"))

            # Connect and send
            server = smtplib.SMTP(config["smtp_host"], config["smtp_port"])
            server.starttls()

            if "username" in config and "password" in config:
                server.login(config["username"], config["password"])

            server.send_message(msg)
            server.quit()

            return True

        except Exception:
            return False

    def _send_slack(
        self,
        subject: str,
        message: str,
        severity: str,
        timestamp: Optional[datetime] = None,
    ) -> bool:
        """Send Slack notification."""
        if "slack" not in self.config:
            return False

        if timestamp is None:
            timestamp = datetime.now()

        config = self.config["slack"]

        # Color based on severity
        color_map = {
            "info": "#36a64f",  # Green
            "warning": "#ff9800",  # Orange
            "error": "#f44336",  # Red
        }

        payload = {
            "text": subject,
            "attachments": [
                {
                    "color": color_map.get(severity, "#808080"),
                    "text": message,
                    "footer": "AutoXGBoost MLOps",
                    "ts": int(timestamp.timestamp()),
                }
            ],
        }

        try:
            response = requests.post(
                config["webhook_url"],
                json=payload,
                timeout=10,
            )
            return response.status_code == 200

        except Exception:
            return False

    def _send_webhook(
        self,
        subject: str,
        message: str,
        alert_type: str,
        severity: str,
        timestamp: Optional[datetime] = None,
    ) -> bool:
        """Send webhook notification."""
        if "webhook" not in self.config:
            return False

        if timestamp is None:
            timestamp = datetime.now()

        config = self.config["webhook"]

        payload = {
            "subject": subject,
            "message": message,
            "alert_type": alert_type,
            "severity": severity,
            "timestamp": timestamp.isoformat(),
        }

        try:
            response = requests.post(
                config["url"],
                json=payload,
                headers=config.get("headers", {}),
                timeout=10,
            )
            return response.status_code == 200

        except Exception:
            return False

    def _log_to_file(
        self,
        subject: str,
        message: str,
        alert_type: str,
        severity: str,
        timestamp: Optional[datetime] = None,
    ) -> bool:
        """Log notification to file."""
        if "file" not in self.config:
            self.config["file"] = {"log_dir": "./logs"}

        if timestamp is None:
            timestamp = datetime.now()

        config = self.config["file"]
        log_dir = Path(config["log_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)

        # Create log file name with date
        log_file = log_dir / f"notifications_{timestamp.strftime('%Y%m%d')}.log"

        try:
            with open(log_file, "a") as f:
                log_entry = {
                    "timestamp": timestamp.isoformat(),
                    "severity": severity,
                    "alert_type": alert_type,
                    "subject": subject,
                    "message": message,
                }
                f.write(json.dumps(log_entry) + "\n")

            return True

        except Exception:
            return False

    def _format_drift_message(
        self,
        drift_score: float,
        drifted_features: List[str],
        timestamp: datetime,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Format drift alert message."""
        lines = [
            f"Data drift detected at {timestamp}",
            "",
            f"Drift Score: {drift_score:.2%}",
            f"Drifted Features ({len(drifted_features)}):",
        ]

        for feature in drifted_features[:10]:  # Show up to 10
            lines.append(f"  - {feature}")

        if len(drifted_features) > 10:
            lines.append(f"  ... and {len(drifted_features) - 10} more")

        if additional_info:
            lines.append("")
            lines.append("Additional Information:")
            for key, value in additional_info.items():
                lines.append(f"  {key}: {value}")

        lines.append("")
        lines.append("Action Required: Review model and consider retraining")

        return "\n".join(lines)

    def _format_performance_message(
        self,
        degraded_metrics: List[Dict[str, Any]],
        timestamp: datetime,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Format performance degradation message."""
        lines = [
            f"Performance degradation detected at {timestamp}",
            "",
            f"Degraded Metrics ({len(degraded_metrics)}):",
        ]

        for metric_info in degraded_metrics:
            lines.append(f"  - {metric_info['metric']}")
            lines.append(f"    Baseline: {metric_info['baseline']:.4f}")
            lines.append(f"    Current: {metric_info['current']:.4f}")
            lines.append(f"    Change: {metric_info['change_pct']:.2f}%")

        if additional_info:
            lines.append("")
            lines.append("Additional Information:")
            for key, value in additional_info.items():
                lines.append(f"  {key}: {value}")

        lines.append("")
        lines.append("Action Required: Investigate performance drop and consider retraining")

        return "\n".join(lines)

    def _format_retraining_message(
        self,
        status: str,
        metrics: Optional[Dict[str, float]],
        training_duration: Optional[float],
        timestamp: datetime,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Format retraining notification message."""
        lines = [
            f"Model retraining completed at {timestamp}",
            "",
            f"Status: {status.upper()}",
        ]

        if training_duration:
            lines.append(f"Duration: {training_duration:.1f}s")

        if metrics:
            lines.append("")
            lines.append("Performance Metrics:")
            for metric, value in metrics.items():
                lines.append(f"  {metric}: {value:.4f}")

        if additional_info:
            lines.append("")
            lines.append("Additional Information:")
            for key, value in additional_info.items():
                lines.append(f"  {key}: {value}")

        return "\n".join(lines)

    def get_notification_history(self) -> List[Dict[str, Any]]:
        """Get notification history.

        Returns:
            List of notification records
        """
        return self.notification_history.copy()

    def clear_history(self) -> None:
        """Clear notification history."""
        self.notification_history.clear()
