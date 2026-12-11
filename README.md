# Visual Algorithm Lab

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-3%20Pytest%20Passing-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Interactive experiments in **image quantization** and **multi-line transit routing**, with reproducible benchmarks, visual comparisons, and an interactive Streamlit explorer.

![Image Quantization Comparison](assets/quantization_comparison.png)

---

## Experiment 1 · Image Quantization (Uniform vs Median-Cut vs K-Means)

Compares fixed bit-bucket quantization against adaptive color-space partitioning on a synthetic multi-gradient and hard-edge scene across palette sizes `k = 4, 8, 16, 32`.

| Method | k = 4 (PSNR / SSIM) | k = 8 (PSNR / SSIM) | k = 16 (PSNR / SSIM) | k = 32 (PSNR / SSIM) |
| :--- | ---: | ---: | ---: | ---: |
| **Uniform** | 10.39 dB / 0.526 | 10.39 dB / 0.526 | 15.54 dB / 0.720 | 15.54 dB / 0.720 |
| **Median-Cut** | 16.70 dB / 0.845 | 20.29 dB / 0.879 | 25.61 dB / 0.922 | **29.98 dB** / 0.930 |
| **K-Means** | **17.90 dB / 0.859** | **20.63 dB / 0.901** | **28.17 dB / 0.944** | 29.96 dB / **0.943** |

* **Key insight:** Uniform quantization wastes palette buckets on unused RGB corners (`15.54 dB` at `k=16`), whereas K-Means reaches `28.17 dB` (`+12.63 dB`) and `0.944 SSIM` with only 16 colors.

---

## Experiment 2 · Transfer-Aware Transit Routing (Dijkstra vs A* vs State-Expanded)

Evaluates shortest-path search over a 16-station, 4-line urban network (`Blue`, `Emerald`, `Amber`, `Violet`) where minimizing raw in-vehicle minutes alone creates excessive platform transfers.

![Transit Routing Comparison](assets/transit_routing_comparison.png)

| OD Pair | Time-Optimal (Dijkstra / A*) | Transfer-Aware (`penalty=7m`) | Tradeoff |
| :--- | :--- | :--- | :--- |
| **`S06 -> S13`** (North Park → Airport Hub) | `16.5 min`, **3 transfers** | `21.3 min`, **1 transfer** | `+4.8 min` saves **2 transfers** |
| **`S10 -> S09`** (Old Town → University) | `18.5 min`, **4 transfers** | `20.9 min`, **1 transfer** | `+2.4 min` saves **3 transfers** |
| **`S02 -> S13`** (Harbor → Airport Hub) | `15.5 min`, **2 transfers** | `17.3 min`, **1 transfer** | `+1.8 min` saves **1 transfer** |
| **`S01 -> S16`** (Westgate → Innovation Bay) | `18.5 min`, **0 transfers** | `18.5 min`, **0 transfers** | Optimal spine unchanged |

* **A\* speedup:** Admissible Euclidean lower-bound heuristics cut mean expanded states from `29.5` (Dijkstra) down to `24.2` (`-18%`) while guaranteeing identical travel times.

---

## 5-Minute Quickstart

```bash
pip install -r requirements.txt

# Run tests
pytest -v

# Regenerate reproducible benchmarks & charts
python generate_visuals.py

# Launch interactive Streamlit app
streamlit run app.py
```
