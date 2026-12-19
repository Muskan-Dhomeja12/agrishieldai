"""Extensible NetworkX operational dependency engine and Plotly domino-effect visualizer."""

from __future__ import annotations

from typing import Any

import networkx as nx
import plotly.graph_objects as go

from schemas import CropAssessment, FarmProfile, OperationalImpactItem


# Node metadata: canonical name -> {category, layer, y_pos, explanation, consequence, mitigation}
OPERATION_REGISTRY: dict[str, dict[str, Any]] = {
    "Crop Health": {
        "layer": 1,
        "y": 0.50,
        "short_label": "Crop Health",
        "explanation": "Leaf or plant stress may reduce photosynthetic capacity and slow crop vigor if symptoms spread.",
        "consequence": "Potential localized yield loss and uneven crop maturity.",
        "mitigation": "Scout representative rows beyond the photographed plant and document progression.",
    },
    "Pest and Disease Management": {
        "layer": 1,
        "y": 0.14,
        "short_label": "Pest & Disease<br>Mgmt",
        "explanation": "Suspected condition may require expert inspection and targeted management actions.",
        "consequence": "Unplanned scouting time and potential diagnostic or intervention expenses.",
        "mitigation": "Seek qualified agronomist or KVK confirmation before disease-specific spending.",
    },
    "Irrigation": {
        "layer": 2,
        "y": 0.86,
        "short_label": "Irrigation",
        "explanation": "Overhead moisture or poor drainage can worsen fungal or bacterial spread pressure.",
        "consequence": "Possible need to adjust watering schedule or improve drainage to limit leaf wetness.",
        "mitigation": "Avoid prolonged leaf wetness; inspect drainage in low-lying patches.",
    },
    "Labour Management": {
        "layer": 2,
        "y": 0.50,
        "short_label": "Labour<br>Management",
        "explanation": "Additional scouting, rogueing of badly damaged debris, or approved intervention adds labour hours.",
        "consequence": "Competition with routine farm tasks and potential extra wage costs.",
        "mitigation": "Prioritize scarce workers toward high-risk zones and verification tasks.",
    },
    "Inventory Management": {
        "layer": 2,
        "y": 0.14,
        "short_label": "Inventory<br>Management",
        "explanation": "On-hand protective gear, sanitation supplies, or approved inputs may be drawn down faster.",
        "consequence": "Potential stockouts if a broader response is later confirmed necessary.",
        "mitigation": "Audit current stock levels before committing to field-wide operations.",
    },
    "Procurement": {
        "layer": 3,
        "y": 0.14,
        "short_label": "Procurement",
        "explanation": "If stock is limited, sourcing confirmed inputs or tools may introduce supplier lead times.",
        "consequence": "Delayed response window and higher rush-purchase or transport expenses.",
        "mitigation": "Check local supplier availability and pricing early; buy only after confirmation.",
    },
    "Harvesting": {
        "layer": 3,
        "y": 0.58,
        "short_label": "Harvesting",
        "explanation": "Affected plots may need selective harvesting, sorting, or adjusted harvest timing.",
        "consequence": "Lower marketable volume per pass and higher harvest-handling effort.",
        "mitigation": "Plan separate handling for visibly stressed sections to protect sound produce.",
    },
    "Quality Management": {
        "layer": 3,
        "y": 0.86,
        "short_label": "Quality<br>Management",
        "explanation": "Disease stress can cause blemishes, smaller fruit/grain size, or grading downgrades.",
        "consequence": "Greater share of lower-grade produce and reduced price realization.",
        "mitigation": "Sort and grade harvested output carefully before packing or dispatch.",
    },
    "Storage": {
        "layer": 4,
        "y": 0.78,
        "short_label": "Storage",
        "explanation": "Compromised produce entering storage carries higher spoilage and post-harvest loss risk.",
        "consequence": "Shorter shelf life and potential cross-spoilage inside crates or godowns.",
        "mitigation": "Keep suspect lots segregated, dry, and well-ventilated; monitor daily.",
    },
    "Logistics": {
        "layer": 4,
        "y": 0.48,
        "short_label": "Logistics",
        "explanation": "Altered harvest volumes, staggered pickups, or expedited dispatch affect transport planning.",
        "consequence": "Underutilized vehicle capacity or extra transport trips.",
        "mitigation": "Consolidate dispatches and communicate revised volume estimates to buyers.",
    },
    "Market Sales": {
        "layer": 5,
        "y": 0.65,
        "short_label": "Market Sales",
        "explanation": "Reduced marketable quantity or lower grade directly affects expected buyer payouts.",
        "consequence": "Potential price discounts, buyer rejections, or shortfall against commitments.",
        "mitigation": "Share realistic harvest timing and grade expectations with buyers early.",
    },
    "Finance": {
        "layer": 6,
        "y": 0.42,
        "short_label": "Finance",
        "explanation": "Combined impact of unplanned operational expenses and potential revenue shortfall.",
        "consequence": "Cash-flow pressure and reduced revenue retained relative to initial plan.",
        "mitigation": "Use budget-aware scenario planning and cap spending to verified, high-value actions.",
    },
}

DEFAULT_EDGES: list[tuple[str, str, str]] = [
    ("Crop Health", "Harvesting", "Potential yield reduction"),
    ("Crop Health", "Quality Management", "Possible grading/size impact"),
    ("Crop Health", "Pest and Disease Management", "Triggers inspection"),
    ("Crop Health", "Irrigation", "Moisture management review"),
    ("Irrigation", "Crop Health", "Microclimate feedback"),
    ("Pest and Disease Management", "Labour Management", "Scouting & action effort"),
    ("Pest and Disease Management", "Inventory Management", "Supply utilization"),
    ("Inventory Management", "Procurement", "Replenishment if short"),
    ("Procurement", "Finance", "Unplanned input spend"),
    ("Labour Management", "Finance", "Incremental labour expense"),
    ("Labour Management", "Harvesting", "Crew allocation trade-off"),
    ("Harvesting", "Storage", "Lot segregation needs"),
    ("Harvesting", "Logistics", "Dispatch volume shifts"),
    ("Harvesting", "Market Sales", "Marketable volume"),
    ("Quality Management", "Storage", "Post-harvest shelf life"),
    ("Quality Management", "Market Sales", "Grade & price tier"),
    ("Storage", "Logistics", "Timing of movement"),
    ("Logistics", "Market Sales", "Delivery reliability"),
    ("Market Sales", "Finance", "Revenue realization"),
]


class OperationalDependencyEngine:
    """Reusable graph-based dependency engine mapping crop health issues to farm operations."""

    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        self.metadata: dict[str, dict[str, Any]] = {}
        self._load_defaults()

    def _load_defaults(self) -> None:
        for name, meta in OPERATION_REGISTRY.items():
            self.add_operation(name, meta)
        for src, dst, label in DEFAULT_EDGES:
            self.add_dependency(src, dst, label)

    def add_operation(self, name: str, metadata: dict[str, Any]) -> None:
        """Add or update an operational node (extensibility hook)."""
        self.metadata[name] = dict(metadata)
        self.graph.add_node(name, **metadata)

    def add_dependency(self, source: str, target: str, relationship: str = "") -> None:
        """Add a directed dependency edge between two operations (extensibility hook)."""
        if source not in self.graph:
            self.add_operation(source, {"layer": 3, "y": 0.5, "short_label": source})
        if target not in self.graph:
            self.add_operation(target, {"layer": 4, "y": 0.5, "short_label": target})
        self.graph.add_edge(source, target, relationship=relationship)

    def _get_shortest_path_text(self, target: str, root: str = "Crop Health") -> str:
        if target == root:
            return "Suspected Issue → Crop Health"
        try:
            path = nx.shortest_path(self.graph, source=root, target=target)
            return " → ".join(path)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return f"Direct check: {target}"

    def analyze_impacts(
        self,
        assessment: CropAssessment,
        farm: FarmProfile,
    ) -> tuple[list[OperationalImpactItem], dict[str, str]]:
        """Evaluate which operations are potentially affected without claiming certainty.

        Returns (table_items, node_status_map).
        """
        status = assessment.assessment_status
        severity = assessment.visible_severity
        ai_ops = set(assessment.potentially_affected_operations or [])
        affected_ratio = farm.affected_acres / farm.total_farm_acres if farm.total_farm_acres > 0 else 0.0

        node_status: dict[str, str] = {}

        if status in ("healthy", "invalid_image"):
            for op in self.graph.nodes:
                node_status[op] = "Low Immediate Exposure"
            if status == "healthy":
                node_status["Crop Health"] = "Monitor Closely"
            items = [
                OperationalImpactItem(
                    operation=op,
                    impact_status=node_status[op],  # type: ignore[arg-type]
                    priority="Low",
                    impact_explanation=(
                        "Routine monitoring only — no disease symptoms observed in the submitted image."
                        if status == "healthy"
                        else "Assessment pending a clearer, valid crop image before mapping operational impacts."
                    ),
                    business_consequence=(
                        "No immediate disruption indicated from visual screening."
                        if status == "healthy"
                        else "Cannot assess downstream business consequence until image is resubmitted."
                    ),
                    suggested_mitigation=(
                        "Maintain normal scouting schedule and crop records."
                        if status == "healthy"
                        else "Upload a sharp, well-lit image of the affected crop tissue."
                    ),
                    dependency_path=self._get_shortest_path_text(op),
                )
                for op in ["Crop Health", "Pest and Disease Management", "Harvesting", "Market Sales", "Finance"]
            ]
            return items, node_status

        # Determine upstream flagged nodes from AI output + core heuristic
        primary_flagged: set[str] = {"Crop Health", "Pest and Disease Management"}
        primary_flagged.update(op for op in ai_ops if op in self.graph.nodes)

        # Constrain indirect vs direct realistically based on severity and reported affected area
        downstream_harvest_active = (
            severity in ("moderate", "high")
            or affected_ratio >= 0.15
            or farm.growth_stage in ("Fruiting / Grain Filling", "Maturity / Pre-Harvest", "Post-Harvest")
        )
        limited_inputs = any(word in farm.input_availability.lower() for word in ("limited", "none", "moderate"))
        tight_labour = farm.available_workers <= 2

        for op in self.graph.nodes:
            if op in primary_flagged:
                # Only promote to Potentially Affected when meaningfully tied to symptoms/severity
                if op in ("Crop Health", "Pest and Disease Management"):
                    node_status[op] = "Potentially Affected"
                elif op in ("Storage", "Logistics") and not downstream_harvest_active:
                    node_status[op] = "Indirect Exposure"
                elif op == "Procurement" and not limited_inputs:
                    node_status[op] = "Monitor Closely"
                else:
                    node_status[op] = "Potentially Affected"
            elif op == "Finance":
                node_status[op] = "Indirect Exposure"
            elif op in ("Harvesting", "Quality Management", "Market Sales") and downstream_harvest_active:
                node_status[op] = "Monitor Closely"
            elif op == "Labour Management" and (tight_labour or affected_ratio >= 0.15):
                node_status[op] = "Monitor Closely"
            elif op == "Inventory Management" and limited_inputs:
                node_status[op] = "Monitor Closely"
            elif op == "Procurement" and limited_inputs and severity in ("moderate", "high"):
                node_status[op] = "Monitor Closely"
            else:
                node_status[op] = "Low Immediate Exposure"

        # Reachability check: mark reachable descendants from primary_flagged as at least Indirect Exposure
        # only if not already stronger and only for non-trivial risk
        if severity in ("moderate", "high") or status == "suspected_disease":
            for src in list(primary_flagged):
                if src not in self.graph:
                    continue
                for desc in nx.descendants(self.graph, src):
                    if node_status.get(desc) == "Low Immediate Exposure" and desc in ("Finance", "Market Sales"):
                        node_status[desc] = "Indirect Exposure"

        status_rank = {
            "Potentially Affected": 0,
            "Monitor Closely": 1,
            "Indirect Exposure": 2,
            "Low Immediate Exposure": 3,
        }

        items: list[OperationalImpactItem] = []
        for op in self.graph.nodes:
            op_status = node_status[op]
            meta = self.metadata.get(op, {})
            if op_status == "Potentially Affected":
                priority = "High" if (severity == "high" or op in ("Crop Health", "Pest and Disease Management")) else "Medium"
            elif op_status == "Monitor Closely":
                priority = "Medium" if severity in ("moderate", "high") else "Low"
            else:
                priority = "Low"

            extra_note = ""
            if op == "Labour Management" and tight_labour:
                extra_note = f" Current workforce ({farm.available_workers} worker(s)) may constrain rapid scouting."
            elif op == "Procurement" and limited_inputs:
                extra_note = " Local input availability is reported as constrained, so lead times may matter."
            elif op == "Finance":
                extra_note = f" Exposure scales with user-reported affected area ({affected_ratio * 100:.1f}% of farm)."

            items.append(
                OperationalImpactItem(
                    operation=op,
                    impact_status=op_status,  # type: ignore[arg-type]
                    priority=priority,  # type: ignore[arg-type]
                    impact_explanation=meta.get("explanation", "Potential operational dependency.") + extra_note,
                    business_consequence=meta.get("consequence", "Potential indirect cost or schedule impact."),
                    suggested_mitigation=meta.get("mitigation", "Monitor and verify with a local expert."),
                    dependency_path=self._get_shortest_path_text(op),
                )
            )

        items.sort(key=lambda x: (status_rank[x.impact_status], {"High": 0, "Medium": 1, "Low": 2}[x.priority], x.operation))
        return items, node_status

    def build_plotly_graph(
        self,
        node_status: dict[str, str],
        assessment: CropAssessment,
    ) -> go.Figure:
        """Render an interactive directed operational domino-effect graph using Plotly."""
        # Add visual trigger node at layer 0
        trigger_label = (
            "Suspected<br>Crop Issue"
            if assessment.assessment_status == "suspected_disease"
            else "Uncertain<br>Symptom"
            if assessment.assessment_status == "uncertain"
            else "Routine<br>Health Check"
            if assessment.assessment_status == "healthy"
            else "Image<br>Pending"
        )

        positions: dict[str, tuple[float, float]] = {"__trigger__": (0.0, 0.34)}
        for name, meta in self.metadata.items():
            positions[name] = (float(meta.get("layer", 3)), float(meta.get("y", 0.5)))

        status_palette = {
            "Trigger": (
                "#DC2626" if assessment.assessment_status == "suspected_disease" else "#12372A",
                "#FEF2F2" if assessment.assessment_status == "suspected_disease" else "#E8F3EB",
            ),
            "Potentially Affected": ("#DC2626", "#FEF2F2"),
            "Monitor Closely": ("#F59E0B", "#FFFBEB"),
            "Indirect Exposure": ("#0284C7", "#F0F9FF"),
            "Low Immediate Exposure": ("#94A3B8", "#F8FAFC"),
        }

        fig = go.Figure()

        # Subtle vertical column lane bands for presentation clarity
        lanes = [
            (0.0, "Entry"),
            (1.0, "Detection"),
            (2.0, "Resources"),
            (3.0, "Execution"),
            (4.0, "Post-Harvest"),
            (5.0, "Revenue"),
            (6.0, "Finance"),
        ]
        for lx, ltitle in lanes:
            fig.add_annotation(
                x=lx,
                y=1.01,
                text=f"<b>{ltitle}</b>",
                showarrow=False,
                font=dict(size=10, color="#64748B", family="Inter, sans-serif"),
                xref="x",
                yref="y",
            )

        # Draw edges as arrows using annotations + faint lines for hover stability
        all_edges: list[tuple[str, str, str]] = [
            ("__trigger__", "Crop Health", "Leaf/plant stress"),
            ("__trigger__", "Pest and Disease Management", "Verification trigger"),
        ]
        for u, v, data in self.graph.edges(data=True):
            all_edges.append((u, v, str(data.get("relationship", ""))))

        for u, v, rel in all_edges:
            if u not in positions or v not in positions:
                continue
            x0, y0 = positions[u]
            x1, y1 = positions[v]
            src_status = "Trigger" if u == "__trigger__" else node_status.get(u, "Low Immediate Exposure")
            dst_status = node_status.get(v, "Low Immediate Exposure")

            if src_status in ("Trigger", "Potentially Affected") and dst_status in ("Potentially Affected", "Monitor Closely"):
                line_color = "rgba(220, 38, 38, 0.55)"
                line_width = 2.0
            elif dst_status in ("Indirect Exposure", "Monitor Closely"):
                line_color = "rgba(245, 158, 11, 0.52)"
                line_width = 1.6
            else:
                line_color = "rgba(100, 116, 139, 0.25)"
                line_width = 1.1

            dx, dy = x1 - x0, y1 - y0
            dist = (dx * dx + dy * dy) ** 0.5 or 1.0
            pad_start = 0.20 if abs(dx) > 0.4 else 0.08
            pad_end = 0.30 if abs(dx) > 0.4 else 0.11

            ax = x0 + (dx / dist) * pad_start
            ay = y0 + (dy / dist) * (pad_start * 0.42)
            bx = x1 - (dx / dist) * pad_end
            by = y1 - (dy / dist) * (pad_end * 0.16)

            fig.add_annotation(
                x=bx,
                y=by,
                ax=ax,
                ay=ay,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.0,
                arrowwidth=line_width,
                arrowcolor=line_color,
                opacity=0.95,
            )

            if rel:
                fig.add_trace(
                    go.Scatter(
                        x=[(x0 + x1) / 2],
                        y=[(y0 + y1) / 2],
                        mode="markers",
                        marker=dict(size=8, color="rgba(0,0,0,0)"),
                        hoverinfo="text",
                        hovertext=f"{u.replace('__trigger__', 'Crop Issue')} → {v}: {rel}",
                        showlegend=False,
                    )
                )

        # Group nodes by status for legend clarity
        legend_order = [
            "Trigger",
            "Potentially Affected",
            "Monitor Closely",
            "Indirect Exposure",
            "Low Immediate Exposure",
        ]
        grouped: dict[str, list[str]] = {key: [] for key in legend_order}
        grouped["Trigger"].append("__trigger__")
        for op in self.graph.nodes:
            st = node_status.get(op, "Low Immediate Exposure")
            grouped.setdefault(st, []).append(op)

        for status_label in legend_order:
            nodes = grouped.get(status_label, [])
            if not nodes:
                continue
            border_color, fill_color = status_palette[status_label]
            xs = [positions[n][0] for n in nodes]
            ys = [positions[n][1] for n in nodes]
            labels = [trigger_label if n == "__trigger__" else self.metadata[n].get("short_label", n) for n in nodes]
            hover_texts = [
                f"<b>Entry Point</b><br>{assessment.suspected_disease}"
                if n == "__trigger__"
                else (
                    f"<b>{n}</b><br>"
                    f"Status: {status_label}<br>"
                    f"{self.metadata[n].get('explanation', '')}"
                )
                for n in nodes
            ]
            display_name = "Entry Point" if status_label == "Trigger" else status_label
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers+text",
                    name=display_name,
                    text=labels,
                    textposition="middle center",
                    textfont=dict(size=10.5, color="#172B20", family="Inter, sans-serif"),
                    marker=dict(
                        size=64 if status_label == "Trigger" else 62,
                        symbol="square",
                        color=fill_color,
                        line=dict(color=border_color, width=2.2),
                    ),
                    hoverinfo="text",
                    hovertext=hover_texts,
                )
            )

        fig.update_layout(
            height=470,
            margin=dict(l=18, r=18, t=42, b=28),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F7F9F6",
            title=dict(
                text="Operational Domino-Effect Map — Potential Cascading Dependencies",
                font=dict(size=14, color="#12372A", family="Inter, sans-serif"),
                x=0.01,
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.10,
                xanchor="center",
                x=0.5,
                font=dict(size=11, color="#64748B"),
            ),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                range=[-0.48, 6.48],
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                range=[-0.02, 1.09],
            ),
        )
        return fig
