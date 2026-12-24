# Infrastructure — Virtualized Edge-Cloud

ENSIAS — Virtualization module (Pr Karima MOUMANE) — Group G2.

Real historical data (Hong Kong EPD marine water quality) is replayed as sensor
messages. An AI model (Data & AI team, folder `ai/`) estimates nutrients
(nitrate, TIN, orthophosphate) from 5 simple sensor values. The infrastructure
compares where this model should run: **Cloud**, **Edge** or **Hybrid**.

## Layout

| Folder | Content | Owner |
|---|---|---|
| `data-ai-delivery-v2/` | Model package (`inference.py`, CatBoost models) and `data/hk_demo.csv` (360 real readings, 15 stations, 2024-2025). Used as is by the infrastructure. | Data & AI |
| `simulator/` | Replays `hk_demo.csv` over MQTT (site A = 8 stations, site B = 7) | Infra |
| `edge/` | Edge service: MQTT → AI (depending on mode) → Cloud | Infra |
| `infrastructure/edge/` | Docker Compose for the Edge VM (VirtualBox) | Infra |
| `infrastructure/cloud/` | Docker Compose for the Cloud VM (Azure) — to do | Infra |

## Processing modes (`PROCESSING_MODE`)

| Mode | Edge | Cloud |
|---|---|---|
| `CLOUD` | forwards the raw reading | predicts the 3 nutrients + stores |
| `EDGE` | predicts the 3 nutrients, forwards predictions only | stores |
| `HYBRID` | predicts nitrate + TIN, forwards them with the raw reading | predicts orthophosphate + stores |

## Run on the Edge VM

```bash
cd infrastructure/edge
cp env.example .env          # set PROCESSING_MODE, EDGE_SITE, SIM_RATE, CLOUD_URL
docker compose up -d --build  # mosquitto, edge-service, node-exporter, cadvisor
docker compose --profile sim run --rm simulator   # replay the readings
docker compose logs -f edge-service
```

Per-message measurements are written to `infrastructure/edge/results/edge_metrics.csv`
(timestamps, inference time, payload size).

While `CLOUD_URL` is empty, the Edge publishes its output on the local MQTT topic
`water/cloud/outbox` (useful to test without the Cloud VM).
