# Aquaguard Edge AI Pipeline

Zero-dependency Python 3 training and export pipeline for Aquaguard's water potability & contamination classifier.

## Run Training & Export
```bash
python edge-ai/train_edge_model.py
```

This generates two synchronized artifacts from the exact same trained weights:
1. `esp32_firmware/aquaguard_edge_model.h` — C++ header for ESP32 on-device inference.
2. `aquaguard-dashboard/src/edgeAi/modelWeights.json` — JSON weights & evaluation metrics for browser-side edge inference.

