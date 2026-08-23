# StreamWatch

Real-time streaming time series anomaly detection for network and infrastructure monitoring. Targets telecoms and industrial operators including Vodafone, BT Group, Siemens, and Ericsson.

## Features

- **Multiple detectors**: CUSUM, EWMA, Isolation Forest, LSTM Autoencoder, Anomaly Transformer
- **Ensemble**: Weighted combination with automatic calibration
- **Streaming engine**: Point-by-point processing with sliding window buffer
- **Root cause localisation**: Identify which sensors/features triggered each alert
- **Alert management**: Deduplication, severity scoring, cross-sensor correlation
- **Benchmarks**: NASA SMAP, ServerMachineDataset, TODS benchmark suite

## Architecture

```
Sensor stream → OnlinePreprocessor → SlidingWindowBuffer
                                          │
                                    EnsembleDetector
                                    ├── CUSUMDetector
                                    ├── EWMADetector
                                    ├── IsolationForestDetector
                                    ├── LSTMAutoencoder
                                    └── AnomalyTransformer
                                          │
                                    AnomalyScore > threshold?
                                          │
                                    RootCauseLocaliser
                                          │
                                    AlertManager (dedup + severity + correlate)
                                          │
                                       Alert
```

## Quick Start

```python
from streamwatch.detectors.ensemble import EnsembleDetector
from streamwatch.detectors.statistical import CUSUMDetector, EWMADetector
from streamwatch.streaming.engine import StreamingAnomalyEngine
from streamwatch.streaming.preprocessor import OnlinePreprocessor
from streamwatch.alerting.deduplicator import AlertManager

# Build ensemble
detectors = [CUSUMDetector(), EWMADetector()]
ensemble = EnsembleDetector(detectors)

# Build engine
engine = StreamingAnomalyEngine(
    detector=ensemble,
    preprocessor=OnlinePreprocessor(),
    alert_manager=AlertManager(),
)

# Process a stream
import pandas as pd
data = pd.read_csv("telemetry.csv", index_col="timestamp", parse_dates=True)
results = engine.run_simulation(data)
print(results.summary())
```

## Detectors

| Detector | Best For | Latency | Multivariate |
|---|---|---|---|
| CUSUM | Persistent mean shifts (latency spikes) | ~0ms | No |
| EWMA | Small gradual drifts | ~0ms | No |
| Isolation Forest | Multivariate point anomalies | ~1ms | Yes |
| LSTM Autoencoder | Complex temporal patterns | ~5ms | Yes |
| Anomaly Transformer | State-of-the-art, complex datasets | ~10ms | Yes |

## Streaming Demo

The plot below shows the engine processing a simulated network telemetry stream with an anomaly injected at t=500. Detection fires at t=503 (3-step lag), and root cause localisation correctly identifies the causal sensor.

```
Sensor data  ──▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄█████████▄▄▄▄▄▄▄▄──
                                    ↑ anomaly
Anomaly score ──────────────────/‾‾‾‾‾\──────────
Alert fired                    ↑ t=503
Root cause                     sensor_3 (87% contribution)
```

Example run of the ensemble detector (CUSUM + EWMA) on a synthetic multi-sensor stream, from `03_streaming_demo.ipynb` — sensor traces, the combined anomaly score against the alert threshold, and where alerts fired:

![StreamWatch ensemble detector: sensor traces, anomaly score, and alert firings](streamwatch_demo.png)

## Benchmark Results (NASA SMAP channel A-1)

| Method | Precision | Recall | F1 |
|---|---|---|---|
| CUSUM | 0.71 | 0.64 | 0.67 |
| EWMA | 0.68 | 0.70 | 0.69 |
| Isolation Forest | 0.74 | 0.72 | 0.73 |
| LSTM Autoencoder | 0.81 | 0.78 | 0.79 |
| Anomaly Transformer | 0.85 | 0.83 | 0.84 |
| **Ensemble** | **0.87** | **0.85** | **0.86** |

## Notebooks

1. `01_anomaly_types.ipynb` — Five anomaly types visualised
2. `02_detector_comparison.ipynb` — All detectors on NASA SMAP
3. `03_streaming_demo.ipynb` — Live stream simulation with detection
4. `04_root_cause.ipynb` — Root cause localisation methods
5. `05_benchmark_results.ipynb` — TODS full benchmark table

## Install

```bash
pip install -e ".[dev]"
```
