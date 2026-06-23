"""Optional: Export knowledge graph to Neo4j (Option B)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.graph_builder import KnowledgeGraph


def export_to_neo4j(kg: "KnowledgeGraph") -> None:
    """Push NetworkX graph to Neo4j. Requires Neo4j running locally."""
    from neo4j import GraphDatabase

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
        for node in kg.graph.nodes:
            session.run("MERGE (e:Entity {name: $name})", name=node)
        for src, tgt, data in kg.graph.edges(data=True):
            rel = data.get("relation", "RELATED_TO").replace(" ", "_")
            session.run(
                f"""
                MATCH (a:Entity {{name: $src}}), (b:Entity {{name: $tgt}})
                MERGE (a)-[r:{rel}]->(b)
                """,
                src=src,
                tgt=tgt,
            )
    driver.close()
    print(f"Exported {kg.num_nodes} nodes, {kg.num_edges} edges to Neo4j at {uri}")
