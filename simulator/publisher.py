"""Replay the Hong Kong EPD readings (hk_demo.csv) as sensor messages over MQTT.

Each row of the CSV becomes one MQTT message, as if a sensor at that station had
just measured it. The historical readings are monthly, so they are replayed at an
accelerated rate (--rate messages per second).

Each Edge site replays only its own stations:
  site A -> first 8 stations (alphabetical order)
  site B -> remaining 7 stations
  site ALL -> all 15 stations
"""
import argparse
import csv
import json
import os
import time
import uuid
from pathlib import Path
from threading import Event

import paho.mqtt.client as mqtt

DEFAULT_CSV = Path("data/hk_demo.csv")  # path inside the Docker image
if not DEFAULT_CSV.is_file():  # outside Docker: read it from the Data team folder
    DEFAULT_CSV = Path("data-ai-delivery-v2/data/hk_demo.csv")
MEASURES = ["temperature", "ph", "salinity", "turbidity", "do_mg_l"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay HK EPD readings over MQTT.")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--host", default=os.getenv("MQTT_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")))
    p.add_argument("--topic", default=os.getenv("MQTT_RAW_TOPIC", "water/sensors/raw"))
    p.add_argument("--site", default=os.getenv("EDGE_SITE", "ALL"), choices=["A", "B", "ALL"])
    p.add_argument("--rate", type=float, default=float(os.getenv("SIM_RATE", "5")),
                   help="Messages per second.")
    p.add_argument("--max-messages", type=int, default=None,
                   help="Stop after this many messages (default: whole file once).")
    p.add_argument("--loops", type=int, default=1, help="Replay the file this many times.")
    return p.parse_args()


def stations_for_site(rows: list[dict], site: str) -> set[str]:
    stations = sorted({r["station"] for r in rows})
    if site == "A":
        return set(stations[:8])
    if site == "B":
        return set(stations[8:])
    return set(stations)


def main() -> None:
    args = parse_args()
    if args.rate <= 0:
        raise SystemExit("--rate must be greater than zero")
    if not args.csv.is_file():
        raise SystemExit(f"CSV not found: {args.csv}")

    with args.csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    selected = stations_for_site(rows, args.site)
    rows = sorted((r for r in rows if r["station"] in selected), key=lambda r: r["date"])
    print(f"Site {args.site}: {len(selected)} stations, {len(rows)} readings per loop")

    connected = Event()
    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                         client_id=f"hk-simulator-{args.site}-{uuid.uuid4().hex[:6]}",
                         protocol=mqtt.MQTTv311)
    client.on_connect = lambda c, u, f, rc, p: connected.set() if rc == 0 else print("Refused", rc)
    client.connect(args.host, args.port, keepalive=30)
    client.loop_start()
    if not connected.wait(timeout=10):
        raise SystemExit("Timed out waiting for MQTT connection")

    sent = 0
    period = 1.0 / args.rate
    try:
        for loop in range(args.loops):
            for row in rows:
                payload = {
                    "message_id": f"{args.site}-{loop}-{row['station']}-{row['date']}",
                    "site": args.site,
                    "station": row["station"],
                    "date": row["date"],
                    "measurements": {m: float(row[m]) for m in MEASURES},
                    # Wall-clock time in milliseconds, used to compute end-to-end latency.
                    "sent_at_ms": time.time() * 1000,
                }
                info = client.publish(args.topic, json.dumps(payload, separators=(",", ":")), qos=1)
                info.wait_for_publish(timeout=10)
                sent += 1
                if sent == 1 or sent % 50 == 0:
                    print(f"Published {sent} messages")
                if args.max_messages and sent >= args.max_messages:
                    return
                time.sleep(period)
    finally:
        client.loop_stop()
        client.disconnect()
        print(f"Replay complete: {sent} messages sent")


if __name__ == "__main__":
    main()
