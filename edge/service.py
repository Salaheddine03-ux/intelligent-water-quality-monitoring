"""Edge service for the HK EPD data.

Receives sensor messages from MQTT and, depending on PROCESSING_MODE:
  CLOUD  : no AI at the Edge; the raw reading is forwarded to the Cloud.
  EDGE   : the 3 nutrients are predicted here; only the predictions go to the Cloud.
  HYBRID : nitrate + TIN predicted here (fast local alert); the raw reading is also
           forwarded so the Cloud can predict orthophosphate.

Every message is timestamped so latency can be computed, and one line per message is
appended to results/edge_metrics.csv.
"""
import csv
import json
import os
import time
import urllib.request
from pathlib import Path

import paho.mqtt.client as mqtt

from . import ai_adapter

MODE = os.getenv("PROCESSING_MODE", "EDGE").upper()
SITE = os.getenv("EDGE_SITE", "ALL")
MQTT_HOST = os.getenv("MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
RAW_TOPIC = os.getenv("MQTT_RAW_TOPIC", "water/sensors/raw")
OUTBOX_TOPIC = os.getenv("MQTT_OUTBOX_TOPIC", "water/cloud/outbox")
CLOUD_URL = os.getenv("CLOUD_URL", "").strip()          # e.g. http://10.8.0.1:8000/ingest
METRICS_FILE = Path(os.getenv("METRICS_FILE", "results/edge_metrics.csv"))
HYBRID_EDGE_TARGETS = ["nitrate", "tin"]

if MODE not in {"CLOUD", "EDGE", "HYBRID"}:
    raise SystemExit(f"Unknown PROCESSING_MODE: {MODE}")

METRIC_COLUMNS = ["message_id", "mode", "site", "station", "sent_at_ms", "edge_received_ms",
                  "inference_ms", "edge_sent_ms", "payload_bytes", "forward_ok", "forward_ms"]


def now_ms() -> float:
    return time.time() * 1000


def build_outbound(message: dict, received_ms: float) -> tuple[dict, float]:
    """Return the payload sent to the Cloud and the time spent in AI inference."""
    base = {"message_id": message["message_id"], "mode": MODE, "site": SITE,
            "station": message["station"], "date": message["date"],
            "sent_at_ms": message["sent_at_ms"], "edge_received_ms": received_ms}
    started = time.perf_counter()
    if MODE == "CLOUD":
        base["measurements"] = message["measurements"]
        predictions = {}
    elif MODE == "EDGE":
        predictions = ai_adapter.predict_all(message)
    else:  # HYBRID
        base["measurements"] = message["measurements"]
        predictions = ai_adapter.predict_targets(message, HYBRID_EDGE_TARGETS)
    inference_ms = (time.perf_counter() - started) * 1000
    base["edge_predictions"] = predictions
    base["edge_inference_ms"] = inference_ms
    return base, inference_ms


def forward(client: mqtt.Client, payload: dict) -> tuple[bool, float, int]:
    """Send to the Cloud API if CLOUD_URL is set, otherwise to a local MQTT topic."""
    payload["edge_sent_ms"] = now_ms()
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    started = time.perf_counter()
    ok = True
    if CLOUD_URL:
        try:
            req = urllib.request.Request(CLOUD_URL, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                ok = 200 <= resp.status < 300
        except Exception as error:  # network errors must not stop the Edge
            ok = False
            print(f"Forward failed: {error}")
    else:
        client.publish(OUTBOX_TOPIC, body, qos=1)
    return ok, (time.perf_counter() - started) * 1000, len(body)


def main() -> None:
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not METRICS_FILE.exists()
    metrics = METRICS_FILE.open("a", newline="")
    writer = csv.DictWriter(metrics, fieldnames=METRIC_COLUMNS)
    if new_file:
        writer.writeheader()

    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                         client_id=f"edge-service-{SITE}", protocol=mqtt.MQTTv311)
    stats = {"ok": 0, "errors": 0}

    def on_connect(c, u, flags, rc, props):
        if rc == 0:
            c.subscribe(RAW_TOPIC, qos=1)
            target = CLOUD_URL or f"MQTT topic {OUTBOX_TOPIC}"
            print(f"Edge {SITE} ready | mode={MODE} | forwarding to {target}")

    def on_message(c, u, msg):
        received = now_ms()
        try:
            message = json.loads(msg.payload)
            outbound, inference_ms = build_outbound(message, received)
            ok, forward_ms, size = forward(c, outbound)
        except Exception as error:
            stats["errors"] += 1
            print(f"Rejected message: {error}")
            return
        stats["ok"] += 1
        writer.writerow({"message_id": message["message_id"], "mode": MODE, "site": SITE,
                         "station": message["station"], "sent_at_ms": message["sent_at_ms"],
                         "edge_received_ms": received, "inference_ms": round(inference_ms, 3),
                         "edge_sent_ms": outbound["edge_sent_ms"], "payload_bytes": size,
                         "forward_ok": ok, "forward_ms": round(forward_ms, 3)})
        metrics.flush()
        if stats["ok"] == 1 or stats["ok"] % 50 == 0:
            print(f"[{MODE}] processed={stats['ok']} errors={stats['errors']} "
                  f"last: inference={inference_ms:.1f} ms, payload={size} B, "
                  f"predictions={outbound['edge_predictions']}")

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
    try:
        client.loop_forever()
    finally:
        metrics.close()


if __name__ == "__main__":
    main()
