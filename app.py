"""Interactive Streamlit app for Visual Algorithm Lab."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from visual_lab.quantization import (
    benchmark_quantizers,
    make_synthetic_scene,
    quantize_kmeans,
    quantize_median_cut,
    quantize_uniform,
)
from visual_lab.routing import build_city_network, find_route

st.set_page_config(page_title="Visual Algorithm Lab", page_icon="🎨", layout="wide")
st.title("Visual Algorithm Lab · Quantization & Transit Routing")

tab_q, tab_r = st.tabs(["Image Quantization", "Transit Routing"])

with tab_q:
    k = st.slider("Palette size (k)", min_value=4, max_value=32, value=8, step=4)
    scene = make_synthetic_scene()
    u_img, _ = quantize_uniform(scene, k)
    m_img, _ = quantize_median_cut(scene, k)
    k_img, _ = quantize_kmeans(scene, k)

    c1, c2, c3, c4 = st.columns(4)
    c1.image(scene, caption="Original (24-bit)", use_container_width=True)
    c2.image(u_img, caption=f"Uniform (k={k})", use_container_width=True)
    c3.image(m_img, caption=f"Median-Cut (k={k})", use_container_width=True)
    c4.image(k_img, caption=f"K-Means (k={k})", use_container_width=True)

    rows = [
        {"Method": r.method, "k": r.k, "PSNR (dB)": r.psnr_db, "SSIM": r.ssim_score, "RMSE": r.rmse, "Runtime (ms)": r.runtime_ms}
        for r in benchmark_quantizers(scene, k_values=(k,))
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_r:
    net = build_city_network()
    sids = sorted(net.stations.keys())
    col1, col2, col3 = st.columns(3)
    orig = col1.selectbox("Origin", sids, index=sids.index("S06"))
    dest = col2.selectbox("Destination", sids, index=sids.index("S13"))
    penalty = col3.slider("Transfer Penalty (minutes)", 0.0, 15.0, 7.0, 1.0)

    r_fast = find_route(net, orig, dest, transfer_penalty=0.0, use_astar=True)
    r_pen = find_route(net, orig, dest, transfer_penalty=penalty, use_astar=True)
    st.write(f"**Time-Optimal A*:** `{' -> '.join(r_fast.path)}` | Lines: `{', '.join(r_fast.lines_used)}` | {r_fast.travel_minutes} min | {r_fast.transfers} transfers | {r_fast.nodes_expanded} states")
    st.write(f"**Transfer-Aware (penalty={penalty:g}m):** `{' -> '.join(r_pen.path)}` | Lines: `{', '.join(r_pen.lines_used)}` | {r_pen.travel_minutes} min | {r_pen.transfers} transfers | {r_pen.nodes_expanded} states")
