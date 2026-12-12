from datetime import datetime
import json
import os
import threading
import urllib.error
import urllib.request
import uuid

from config import TELEGRAM_TOKEN_ENV, TELEGRAM_CHAT_ID_ENV


def build_multipart_body(fields, file_field=None):
    """Build a multipart/form-data payload using only the Python standard library."""
    boundary = uuid.uuid4().hex
    parts = []

    for name, value in fields.items():
        parts.append(f"--{boundary}\r\n".encode("utf-8"))
        parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        parts.append(f"{value}\r\n".encode("utf-8"))

    if file_field is not None:
        field_name, filename, content_type, data = file_field
        parts.append(f"--{boundary}\r\n".encode("utf-8"))
        parts.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8")
        )
        parts.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        parts.append(data)
        parts.append(b"\r\n")

    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    content_type_header = f"multipart/form-data; boundary={boundary}"
    return b"".join(parts), content_type_header


class TelegramAlertSender:
    """Sends event snapshots and details via Telegram Bot API using env-var credentials."""

    def __init__(self, token_env=TELEGRAM_TOKEN_ENV, chat_id_env=TELEGRAM_CHAT_ID_ENV, opener=None):
        self.token = os.environ.get(token_env, "").strip()
        self.chat_id = os.environ.get(chat_id_env, "").strip()
        self.opener = opener or urllib.request.urlopen
        self._threads = []

        if not self.token or not self.chat_id:
            raise RuntimeError(
                f"Telegram alerts enabled, but '{token_env}' or '{chat_id_env}' "
                "environment variable is missing."
            )

    def format_caption(self, event, track_ids, classes, region, confirmed=None, confirm_score=0.0):
        when = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tracks_display = track_ids.replace(",", " & ")
        status_line = ""
        if confirmed is True:
            status_line = f"\nModel Confirmation: CONFIRMED ({confirm_score:.2f})"
        elif confirmed is False:
            status_line = "\nModel Confirmation: UNCONFIRMED (rule-only)"

        return (
            f"Traffic Alert: {event['type'].upper()}\n"
            f"Time: {when} (video t={event['timestamp']:.2f}s)\n"
            f"Region: {region}\n"
            f"Tracks: {tracks_display} ({classes})\n"
            f"Rule Score: {event['score']:.2f}"
            f"{status_line}"
        )

    def send_alert_sync(self, caption, snapshot_bytes=None, timeout=10.0):
        """Send a Telegram photo (or text message if no snapshot) synchronously."""
        if snapshot_bytes:
            url = f"https://api.telegram.org/bot{self.token}/sendPhoto"
            body, content_type = build_multipart_body(
                {"chat_id": self.chat_id, "caption": caption},
                file_field=("photo", "event_snapshot.jpg", "image/jpeg", snapshot_bytes),
            )
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": content_type},
                method="POST",
            )
        else:
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            payload = json.dumps({"chat_id": self.chat_id, "text": caption}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )

        try:
            with self.opener(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) >= 400:
                    print(f"Warning: Telegram API returned HTTP {resp.status}")
                    return False
                return True
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"Warning: Failed to send Telegram alert: {exc}")
            return False

    def send_alert_async(self, event, track_ids, classes, region, snapshot_bytes=None, confirmed=None, confirm_score=0.0):
        caption = self.format_caption(
            event, track_ids, classes, region, confirmed=confirmed, confirm_score=confirm_score
        )
        thread = threading.Thread(
            target=self.send_alert_sync,
            args=(caption, snapshot_bytes),
            daemon=True,
        )
        thread.start()
        self._threads = [t for t in self._threads if t.is_alive()]
        self._threads.append(thread)

    def wait_pending(self, timeout=5.0):
        for thread in self._threads:
            thread.join(timeout=timeout)
        self._threads.clear()
