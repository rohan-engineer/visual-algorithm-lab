"""Unit tests for Visual Algorithm Lab quantization and transit routing."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visual_lab.quantization import benchmark_quantizers, make_synthetic_scene
from visual_lab.routing import build_city_network, find_route


def test_quantization_psnr_improves_with_k_and_kmeans_beats_uniform() -> None:
    scene = make_synthetic_scene(width=120, height=80)
    results = benchmark_quantizers(scene, k_values=(4, 16))
    by_key = {(r.method, r.k): r for r in results}

    assert by_key[("K-Means", 16)].psnr_db > by_key[("K-Means", 4)].psnr_db
    assert by_key[("K-Means", 16)].psnr_db > by_key[("Uniform", 16)].psnr_db
    assert 0.0 <= by_key[("Median-Cut", 16)].ssim_score <= 1.0


def test_astar_matches_dijkstra_cost_with_no_more_expansions() -> None:
    net = build_city_network()
    for orig, dest in [("S06", "S13"), ("S01", "S16"), ("S10", "S09")]:
        dijk = find_route(net, orig, dest, transfer_penalty=0.0, use_astar=False)
        astar = find_route(net, orig, dest, transfer_penalty=0.0, use_astar=True)
        assert astar.travel_minutes == dijk.travel_minutes
        assert astar.nodes_expanded <= dijk.nodes_expanded


def test_transfer_penalty_reduces_or_caps_transfers() -> None:
    net = build_city_network()
    fast = find_route(net, "S06", "S13", transfer_penalty=0.0, use_astar=False)
    low_transfer = find_route(net, "S06", "S13", transfer_penalty=7.0, use_astar=True)
    assert low_transfer.transfers <= fast.transfers
    assert low_transfer.travel_minutes >= fast.travel_minutes
