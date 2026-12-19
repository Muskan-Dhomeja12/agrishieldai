"""Tests for the NetworkX operational domino-effect dependency engine."""

from __future__ import annotations

from impact_engine import OperationalDependencyEngine
from sample_data import get_demo_scenarios


EXPECTED_OPERATIONS = {
    "Crop Health",
    "Pest and Disease Management",
    "Irrigation",
    "Labour Management",
    "Inventory Management",
    "Procurement",
    "Harvesting",
    "Quality Management",
    "Storage",
    "Logistics",
    "Market Sales",
    "Finance",
}


def test_graph_contains_all_canonical_operations():
    engine = OperationalDependencyEngine()
    assert EXPECTED_OPERATIONS.issubset(set(engine.graph.nodes))
    assert engine.graph.is_directed()
    assert engine.graph.number_of_edges() >= 15


def test_suspected_disease_impact_traversal_distinguishes_statuses():
    engine = OperationalDependencyEngine()
    demo = get_demo_scenarios()["tomato_early_blight"]
    items, node_status = engine.analyze_impacts(demo["assessment"], demo["farm"])

    assert len(items) == len(engine.graph.nodes)
    assert node_status["Crop Health"] == "Potentially Affected"
    assert node_status["Pest and Disease Management"] == "Potentially Affected"
    assert node_status["Finance"] in ("Indirect Exposure", "Monitor Closely", "Potentially Affected")
    # Ensure graph does NOT blindly mark every operation as definitely/potentially affected
    assert any(st != "Potentially Affected" for st in node_status.values())

    # Plotly figure builds cleanly
    fig = engine.build_plotly_graph(node_status, demo["assessment"])
    assert len(fig.data) > 0


def test_healthy_crop_keeps_low_exposure():
    engine = OperationalDependencyEngine()
    demo = get_demo_scenarios()["healthy_crop"]
    items, node_status = engine.analyze_impacts(demo["assessment"], demo["farm"])

    assert all(st in ("Low Immediate Exposure", "Monitor Closely") for st in node_status.values())
    assert all(item.priority == "Low" for item in items)


def test_engine_is_extensible():
    engine = OperationalDependencyEngine()
    engine.add_operation("Cold Chain Export", {"layer": 5, "y": 0.2, "short_label": "Cold Chain"})
    engine.add_dependency("Storage", "Cold Chain Export", "Export cooling requirement")
    assert "Cold Chain Export" in engine.graph.nodes
    assert engine.graph.has_edge("Storage", "Cold Chain Export")
