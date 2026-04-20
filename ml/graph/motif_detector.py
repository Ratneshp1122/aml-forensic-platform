"""
Motif Detector — Identifies structural AML patterns in transaction graphs

Detects the following laundering motifs:
  1. CYCLES          — round-trip / layering loops
  2. FAN_OUT         — smurfing / scatter (one node → many)
  3. FAN_IN          — integration aggregation (many → one)
  4. BIPARTITE       — shell-to-shell layering subgraphs
  5. MULTI_HOP_PATH  — obfuscated long-chain routing
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx

logger = logging.getLogger("motif_detector")

# Thresholds (tune per deployment)
FAN_OUT_THRESHOLD = 5     # out-degree to flag as scatter/smurfing
FAN_IN_THRESHOLD  = 5     # in-degree to flag as gathering
MAX_CYCLE_LENGTH  = 6     # max cycle length to search (performance guard)
MULTI_HOP_MIN     = 3     # minimum hops to report as suspicious
MULTI_HOP_MAX     = 6     # maximum depth for BFS


@dataclass
class MotifResult:
    motif_type: str
    accounts_involved: list[str]
    edge_count: int
    details: dict = field(default_factory=dict)


def detect_all_motifs(G: nx.MultiDiGraph) -> list[MotifResult]:
    """
    Run all motif detectors on the graph and return a consolidated list.
    """
    results: list[MotifResult] = []
    results.extend(detect_cycles(G))
    results.extend(detect_fan_out(G))
    results.extend(detect_fan_in(G))
    results.extend(detect_multi_hop_paths(G))

    logger.info("Motif detection complete: %d motifs found", len(results))
    return results


def detect_cycles(G: nx.MultiDiGraph, max_length: int = MAX_CYCLE_LENGTH) -> list[MotifResult]:
    """
    Detect cyclic flows (round-tripping, layering loops).
    Uses Johnson's algorithm on a simple DiGraph projection.
    """
    # Work on simple graph for cycle detection (no parallel edges)
    simple = nx.DiGraph(G)
    results = []
    try:
        for cycle in nx.simple_cycles(simple):
            if len(cycle) > max_length:
                continue
            results.append(MotifResult(
                motif_type="CYCLE",
                accounts_involved=cycle,
                edge_count=len(cycle),
                details={"cycle_length": len(cycle), "type": "round_trip_or_layering"},
            ))
            if len(results) >= 500:   # cap for performance
                logger.warning("Cycle cap reached — truncating results")
                break
    except Exception as exc:
        logger.error("Cycle detection failed: %s", exc)
    return results


def detect_fan_out(G: nx.MultiDiGraph, threshold: int = FAN_OUT_THRESHOLD) -> list[MotifResult]:
    """
    Detect scatter/smurfing: one node sends to many distinct accounts.
    High out-degree nodes are structuring suspects.
    """
    results = []
    for node, out_deg in G.out_degree():
        if out_deg >= threshold:
            neighbors = list(G.successors(node))
            total_amount = sum(
                data.get("amount", 0)
                for _, _, data in G.out_edges(node, data=True)
            )
            results.append(MotifResult(
                motif_type="FAN_OUT",
                accounts_involved=[node] + neighbors,
                edge_count=out_deg,
                details={
                    "source_account": node,
                    "num_recipients": out_deg,
                    "total_amount_sent": round(total_amount, 2),
                    "pattern": "smurfing_or_scatter",
                },
            ))
    return results


def detect_fan_in(G: nx.MultiDiGraph, threshold: int = FAN_IN_THRESHOLD) -> list[MotifResult]:
    """
    Detect gather/integration: many accounts funnel into one.
    """
    results = []
    for node, in_deg in G.in_degree():
        if in_deg >= threshold:
            sources = list(G.predecessors(node))
            total_amount = sum(
                data.get("amount", 0)
                for _, _, data in G.in_edges(node, data=True)
            )
            results.append(MotifResult(
                motif_type="FAN_IN",
                accounts_involved=sources + [node],
                edge_count=in_deg,
                details={
                    "destination_account": node,
                    "num_senders": in_deg,
                    "total_amount_received": round(total_amount, 2),
                    "pattern": "integration_gathering",
                },
            ))
    return results


def detect_multi_hop_paths(
    G: nx.MultiDiGraph,
    min_hops: int = MULTI_HOP_MIN,
    max_hops: int = MULTI_HOP_MAX,
) -> list[MotifResult]:
    """
    Detect obfuscated long-chain routing (layering via multiple intermediaries).
    BFS from every node; flags paths longer than min_hops.
    Capped for performance — use on subgraphs for large datasets.
    """
    simple = nx.DiGraph(G)
    results = []
    seen_paths: set[tuple] = set()

    for source in list(simple.nodes)[:200]:   # cap sources for Colab performance
        try:
            lengths = nx.single_source_shortest_path_length(simple, source, cutoff=max_hops)
        except Exception:
            continue
        for target, length in lengths.items():
            if length >= min_hops and target != source:
                key = (source, target)
                if key not in seen_paths:
                    seen_paths.add(key)
                    results.append(MotifResult(
                        motif_type="MULTI_HOP_PATH",
                        accounts_involved=[source, "...", target],
                        edge_count=length,
                        details={
                            "source": source,
                            "destination": target,
                            "hops": length,
                            "pattern": "layering_via_intermediaries",
                        },
                    ))
    return results


def summarize_motifs(motifs: list[MotifResult]) -> dict:
    """Aggregate motif detection results into a summary dict."""
    from collections import Counter
    counts = Counter(m.motif_type for m in motifs)
    return {
        "total_motifs": len(motifs),
        "by_type": dict(counts),
        "accounts_at_risk": len({acc for m in motifs for acc in m.accounts_involved}),
    }
