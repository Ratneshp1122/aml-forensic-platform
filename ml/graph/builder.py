"""
Graph Builder — Converts transaction records to NetworkX MultiDiGraph

Nodes  = Account IDs (from_account_hash / to_account_hash)
Edges  = Transactions (with amount, timestamp, currency, payment_format as attributes)
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Union

import networkx as nx

logger = logging.getLogger("graph_builder")


def build_transaction_graph(
    transactions: list[dict],
    *,
    from_col: str = "from_account_hash",
    to_col:   str = "to_account_hash",
    amount_col: str = "amount_paid_usd",
    ts_col:   str = "timestamp_utc",
    currency_col: str = "payment_currency",
    format_col:   str = "payment_format",
) -> nx.MultiDiGraph:
    """
    Build a directed multigraph from a list of transaction dictionaries.

    Parameters
    ----------
    transactions : list of dicts (each dict = one StandardizedAMLTransaction)
    Returns
    -------
    nx.MultiDiGraph
        Nodes: account_hash strings
        Edges: keyed by (from, to, transaction_index) with full attributes
    """
    G = nx.MultiDiGraph()

    for i, txn in enumerate(transactions):
        src = txn.get(from_col, "UNKNOWN")
        dst = txn.get(to_col, "UNKNOWN")

        # Parse timestamp to float epoch for easy comparison
        ts = txn.get(ts_col)
        if isinstance(ts, datetime):
            ts_epoch = ts.timestamp()
        elif isinstance(ts, str):
            try:
                ts_epoch = datetime.fromisoformat(ts).timestamp()
            except ValueError:
                ts_epoch = 0.0
        else:
            ts_epoch = float(ts or 0)

        edge_attrs = {
            "transaction_id": txn.get("transaction_id", f"txn_{i}"),
            "amount": txn.get(amount_col, 0.0),
            "currency": txn.get(currency_col, "USD"),
            "payment_format": txn.get(format_col, "Unknown"),
            "timestamp_epoch": ts_epoch,
            "RCFM": txn.get("RCFM", 1.0),
            "RPTI_Percent": txn.get("RPTI_Percent", 0.0),
            "SCI_Percent": txn.get("SCI_Percent", 0.0),
            "DRF": txn.get("DRF", 0),
            "AQI": txn.get("AQI", 0.0),
            "is_laundering": txn.get("is_laundering", None),
        }

        G.add_node(src)
        G.add_node(dst)
        G.add_edge(src, dst, **edge_attrs)

    logger.info(
        "Built graph: %d nodes, %d edges from %d transactions",
        G.number_of_nodes(), G.number_of_edges(), len(transactions),
    )
    return G


def graph_summary(G: nx.MultiDiGraph) -> dict:
    """Return basic graph statistics."""
    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "avg_out_degree": sum(d for _, d in G.out_degree()) / max(G.number_of_nodes(), 1),
        "avg_in_degree":  sum(d for _, d in G.in_degree())  / max(G.number_of_nodes(), 1),
        "is_weakly_connected": nx.is_weakly_connected(G) if G.number_of_nodes() > 0 else False,
        "num_weakly_connected_components": nx.number_weakly_connected_components(G),
    }
