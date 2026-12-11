"""Run reproducible benchmarks and generate visual comparison PNGs for visual-algorithm-lab."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from visual_lab.quantization import benchmark_quantizers, make_synthetic_scene
from visual_lab.routing import benchmark_routing, build_city_network, find_route

BG = "#0F172A"
CARD = "#1E293B"
GRID = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
LINE_COLORS = {
    "Blue": "#38BDF8",
    "Emerald": "#10B981",
    "Amber": "#F59E0B",
    "Violet": "#A78BFA",
}


def plot_quantization_benchmark(scene: np.ndarray, results: list, out_path: Path) -> None:
    """Render Original vs Uniform vs Median-Cut vs K-Means at k=8 alongside PSNR curve."""
    k8 = {r.method: r for r in results if r.k == 8}
    fig = plt.figure(figsize=(12.2, 6.8), facecolor=BG)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.22)

    panels = [
        ("Original (24-bit RGB)", scene, None),
        (f"Uniform (k={k8['Uniform'].k})\nPSNR {k8['Uniform'].psnr_db} dB · SSIM {k8['Uniform'].ssim_score}", k8["Uniform"].quantized, k8["Uniform"].palette),
        (f"Median-Cut (k=8)\nPSNR {k8['Median-Cut'].psnr_db} dB · SSIM {k8['Median-Cut'].ssim_score}", k8["Median-Cut"].quantized, k8["Median-Cut"].palette),
        (f"K-Means (k=8)\nPSNR {k8['K-Means'].psnr_db} dB · SSIM {k8['K-Means'].ssim_score}", k8["K-Means"].quantized, k8["K-Means"].palette),
    ]
    for col, (title, img, palette) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(img)
        ax.set_title(title, color=TEXT, fontsize=9.8, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        if palette is not None and len(palette) > 0:
            # Show extracted color palette strip below subplot via inset
            strip = palette[:8].reshape(1, -1, 3)
            ins = ax.inset_axes([0.0, -0.15, 1.0, 0.11])
            ins.imshow(strip, aspect="auto")
            ins.set_xticks([])
            ins.set_yticks([])

    ax_curve = fig.add_subplot(gs[1, :2])
    ax_curve.set_facecolor(CARD)
    ax_curve.tick_params(colors=MUTED)
    for sp in ("top", "right"):
        ax_curve.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_curve.spines[sp].set_color(GRID)
    ax_curve.grid(True, color=GRID, linestyle="--", alpha=0.6)

    for method, color, marker in [("Uniform", "#F43F5E", "o"), ("Median-Cut", "#F59E0B", "s"), ("K-Means", "#38BDF8", "^")]:
        pts = [r for r in results if r.method == method]
        ax_curve.plot([r.k for r in pts], [r.psnr_db for r in pts], marker=marker, linewidth=2.4, color=color, label=method)
    ax_curve.set_xticks([4, 8, 16, 32])
    ax_curve.set_xlabel("Palette Size (k colors)", color=MUTED)
    ax_curve.set_ylabel("PSNR (dB) ↑", color=MUTED)
    ax_curve.set_title("Reconstruction Quality (PSNR) vs Palette Size", color=TEXT, fontsize=11, fontweight="bold")
    ax_curve.legend(frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    ax_ssim = fig.add_subplot(gs[1, 2:])
    ax_ssim.set_facecolor(CARD)
    ax_ssim.tick_params(colors=MUTED)
    for sp in ("top", "right"):
        ax_ssim.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_ssim.spines[sp].set_color(GRID)
    ax_ssim.grid(True, color=GRID, linestyle="--", alpha=0.6)

    for method, color, marker in [("Uniform", "#F43F5E", "o"), ("Median-Cut", "#F59E0B", "s"), ("K-Means", "#38BDF8", "^")]:
        pts = [r for r in results if r.method == method]
        ax_ssim.plot([r.k for r in pts], [r.ssim_score for r in pts], marker=marker, linewidth=2.4, color=color, label=method)
    ax_ssim.set_xticks([4, 8, 16, 32])
    ax_ssim.set_xlabel("Palette Size (k colors)", color=MUTED)
    ax_ssim.set_ylabel("Structural Similarity (SSIM) ↑", color=MUTED)
    ax_ssim.set_title("Perceptual Similarity (SSIM) vs Palette Size", color=TEXT, fontsize=11, fontweight="bold")
    ax_ssim.legend(frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    fig.suptitle("Image Quantization Benchmark: Uniform vs Median-Cut vs K-Means", color=TEXT, fontsize=14, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def plot_transit_routing(routing_rows: list[dict], out_path: Path) -> None:
    """Visualize the 16-station transit graph, Dijkstra vs Transfer-Aware paths, and A* node savings."""
    net = build_city_network()
    fast = find_route(net, "S06", "S13", transfer_penalty=0.0, use_astar=True)
    low_tr = find_route(net, "S06", "S13", transfer_penalty=7.0, use_astar=True)

    fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(12.2, 5.8), facecolor=BG, gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax_map.set_facecolor(CARD)
    for sp in ("top", "right", "bottom", "left"):
        ax_map.spines[sp].set_color(GRID)

    # Base edges
    drawn = set()
    for e in net.edges:
        key = tuple(sorted((e.u, e.v)) + [e.line])
        if key in drawn:
            continue
        drawn.add(key)
        su, sv = net.stations[e.u], net.stations[e.v]
        ax_map.plot([su.x, sv.x], [su.y, sv.y], color=LINE_COLORS[e.line], alpha=0.35, linewidth=2.2, zorder=1)

    # Highlight Transfer-Aware vs Time-Optimal paths
    for route, col, ls, lw, lbl in [
        (fast, "#F43F5E", "--", 3.6, f"Fastest ({fast.travel_minutes}m, {fast.transfers} transfers)"),
        (low_tr, "#10B981", "-", 3.0, f"Transfer-Aware ({low_tr.travel_minutes}m, {low_tr.transfers} transfer{'s' if low_tr.transfers != 1 else ''})"),
    ]:
        xs = [net.stations[sid].x for sid in route.path]
        ys = [net.stations[sid].y for sid in route.path]
        ax_map.plot(xs, ys, linestyle=ls, color=col, linewidth=lw, label=lbl, zorder=3)

    for sid, stn in net.stations.items():
        highlight = sid in ("S06", "S13")
        ax_map.scatter([stn.x], [stn.y], s=110 if highlight else 48, color="#F8FAFC" if highlight else "#94A3B8", edgecolors=BG, zorder=4)
        ax_map.text(stn.x + 0.14, stn.y + 0.14, sid, color=TEXT if highlight else MUTED, fontsize=8.5, fontweight="bold" if highlight else "normal")

    ax_map.set_ylim(0.5, 9.1)
    ax_map.set_xlim(-0.6, 12.2)
    ax_map.set_title("Route Comparison: North Park (S06) → Airport Hub (S13)", color=TEXT, fontsize=11.5, fontweight="bold")
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.legend(frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, loc="upper right", fontsize=8.8)

    # Bar chart: average states expanded across all 4 OD pairs
    ax_bar.set_facecolor(CARD)
    ax_bar.tick_params(colors=MUTED)
    for sp in ("top", "right"):
        ax_bar.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_bar.spines[sp].set_color(GRID)
    ax_bar.grid(axis="y", color=GRID, linestyle="--", alpha=0.6)

    algos = ["Dijkstra (Time-Optimal)", "A* (Euclidean Heuristic)", "Transfer-Aware (penalty=7m)"]
    short_labels = ["Dijkstra\n(0m penalty)", "A* Search\n(0m penalty)", "Transfer-Aware\n(7m penalty)"]
    avg_exp = [
        float(np.mean([r["nodes_expanded"] for r in routing_rows if r["algorithm"] == a]))
        for a in algos
    ]
    bars = ax_bar.bar(short_labels, avg_exp, color=["#F59E0B", "#38BDF8", "#10B981"], width=0.52, zorder=3)
    for b in bars:
        h = b.get_height()
        ax_bar.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", color=TEXT, fontweight="bold", fontsize=10)
    ax_bar.set_ylim(0, max(avg_exp) * 1.22)
    ax_bar.set_ylabel("Mean States Expanded per OD Pair ↓", color=MUTED)
    ax_bar.set_title("Search Work Across 4 Benchmark OD Pairs", color=TEXT, fontsize=11.5, fontweight="bold")
    ax_bar.tick_params(axis="x", colors=TEXT, labelsize=9.5)

    fig.suptitle("Multi-Line Transit Routing: Speed vs Transfer Comfort vs A* Pruning", color=TEXT, fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def build_social_preview(quant_results: list, routing_rows: list, out_path: Path) -> None:
    """Generate 1280x640 Open Graph preview image for visual-algorithm-lab."""
    img = Image.new("RGB", (1280, 640), "#0B1120")
    draw = ImageDraw.Draw(img)
    for gx in range(0, 1280, 64):
        draw.line([(gx, 0), (gx, 640)], fill="#111C33", width=1)
    for gy in range(0, 640, 64):
        draw.line([(0, gy), (1280, gy)], fill="#111C33", width=1)
    draw.rectangle([(0, 0), (14, 640)], fill="#10B981")
    draw.rectangle([(14, 0), (22, 640)], fill="#38BDF8")

    draw.rounded_rectangle([(72, 64), (455, 110)], radius=10, fill="#064E3B", outline="#10B981", width=2)
    draw.text((92, 74), "REPRODUCIBLE VISUAL ALGORITHMS", font=_load_font(20, True), fill="#6EE7B7")
    draw.text((72, 138), "Visual Algorithm Lab", font=_load_font(60, True), fill="#F8FAFC")
    draw.text((72, 222), "Image Quantization & Transfer-Aware Transit Routing Benchmarks", font=_load_font(27), fill="#CBD5E1")

    k16_km = next(r for r in quant_results if r.method == "K-Means" and r.k == 16)
    k16_un = next(r for r in quant_results if r.method == "Uniform" and r.k == 16)
    dijk_exp = np.mean([r["nodes_expanded"] for r in routing_rows if r["algorithm"].startswith("Dijkstra")])
    astar_exp = np.mean([r["nodes_expanded"] for r in routing_rows if r["algorithm"].startswith("A*")])
    savings = (1.0 - astar_exp / dijk_exp) * 100.0 if dijk_exp else 0.0

    cards = [
        (f"{k16_km.psnr_db} dB", f"K-Means PSNR (vs {k16_un.psnr_db})", "#38BDF8"),
        (f"{k16_km.ssim_score:.3f}", "K-Means SSIM at k=16", "#10B981"),
        (f"-{savings:.0f}%", "A* Node Expansions", "#F59E0B"),
        ("4 Lines / 16 Stns", "State-Expanded Transit", "#A78BFA"),
    ]
    for i, (val, lbl, acc) in enumerate(cards):
        cx, y, cw, ch = 72 + i * 289, 345, 265, 165
        draw.rounded_rectangle([(cx, y), (cx + cw, y + ch)], radius=16, fill="#1E293B", outline="#334155", width=2)
        draw.rectangle([(cx + 20, y + 18), (cx + 76, y + 24)], fill=acc)
        sz = 42
        vf = _load_font(sz, True)
        while draw.textlength(val, font=vf) > cw - 40 and sz > 24:
            sz -= 2
            vf = _load_font(sz, True)
        draw.text((cx + 20, y + 48), val, font=vf, fill="#F8FAFC")
        draw.text((cx + 20, y + 114), lbl, font=_load_font(19), fill="#94A3B8")

    draw.text((72, 566), "github.com/rohan-engineer/visual-algorithm-lab  |  Python + Streamlit + Matplotlib + Pytest", font=_load_font(20), fill="#64748B")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def main() -> None:
    scene = make_synthetic_scene()
    q_results = benchmark_quantizers(scene)
    r_rows = benchmark_routing()

    rep_path = ROOT / "reports" / "benchmarks.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "quantization": [
            {
                "method": r.method,
                "k": r.k,
                "psnr_db": r.psnr_db,
                "ssim_score": r.ssim_score,
                "rmse": r.rmse,
                "runtime_ms": r.runtime_ms,
            }
            for r in q_results
        ],
        "routing": r_rows,
    }
    rep_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    assets = ROOT / "assets"
    plot_quantization_benchmark(scene, q_results, assets / "quantization_comparison.png")
    plot_transit_routing(r_rows, assets / "transit_routing_comparison.png")
    build_social_preview(q_results, r_rows, assets / "social_preview.png")
    print("Generated Visual Algorithm Lab benchmarks and PNGs in", assets)


if __name__ == "__main__":
    main()
