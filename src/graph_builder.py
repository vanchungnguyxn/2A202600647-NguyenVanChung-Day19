"""Knowledge graph construction with NetworkX."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx


def normalize_entity(name: str) -> str:
    """Deduplicate entities by normalizing case and whitespace."""
    name = re.sub(r"\s+", " ", name.strip())
    aliases = {
        "inflation reduction act": "Inflation Reduction Act",
        "ira": "Inflation Reduction Act",
        "bloombergnef": "BloombergNEF",
        "bnef": "BloombergNEF",
        "byd auto": "BYD",
        "tesla inc": "Tesla",
        "tesla": "Tesla",
        "catl": "CATL",
        "ford": "Ford",
        "gm": "General Motors",
        "general motors": "General Motors",
        "u.s.": "US",
        "u.s": "US",
        "united states": "US",
        "cox automotive": "Cox Automotive",
        "citi research": "Citi Research",
        "bloomberg nef": "BloombergNEF",
    }
    key = name.lower()
    return aliases.get(key, name)


class KnowledgeGraph:
    def __init__(self) -> None:
        self.graph = nx.DiGraph()

    def add_triple(self, subject: str, predicate: str, obj: str) -> None:
        subj = normalize_entity(subject)
        obj_n = normalize_entity(obj)
        self.graph.add_node(subj, label=subj)
        self.graph.add_node(obj_n, label=obj_n)
        self.graph.add_edge(subj, obj_n, relation=predicate)

    def build_from_triples(self, triples: list[dict[str, str]]) -> None:
        for t in triples:
            self.add_triple(t["subject"], t["predicate"], t["object"])

    def get_neighbors_within_hops(self, entity: str, hops: int = 2) -> list[tuple[str, str, str]]:
        """BFS traversal within N hops. Returns (source, relation, target) triples."""
        start = normalize_entity(entity)
        if start not in self.graph:
            # fuzzy match
            for node in self.graph.nodes:
                if start.lower() in node.lower() or node.lower() in start.lower():
                    start = node
                    break
            else:
                return []

        visited = {start}
        frontier = {start}
        edges: list[tuple[str, str, str]] = []

        for _ in range(hops):
            next_frontier: set[str] = set()
            for node in frontier:
                for _, target, data in self.graph.out_edges(node, data=True):
                    edges.append((node, data.get("relation", "RELATED_TO"), target))
                    if target not in visited:
                        visited.add(target)
                        next_frontier.add(target)
                for source, _, data in self.graph.in_edges(node, data=True):
                    edges.append((source, data.get("relation", "RELATED_TO"), node))
                    if source not in visited:
                        visited.add(source)
                        next_frontier.add(source)
            frontier = next_frontier

        return list(dict.fromkeys(edges))

    def resolve_entity(self, name: str) -> str | None:
        """Tìm node khớp entity (exact → fuzzy → substring trong câu hỏi)."""
        name = normalize_entity(name)
        if name in self.graph:
            return name
        name_l = name.lower()
        for node in self.graph.nodes:
            if node.lower() == name_l:
                return node
        best, best_score = None, 0
        for node in self.graph.nodes:
            nl = node.lower()
            if name_l in nl or nl in name_l:
                score = len(node)
                if score > best_score:
                    best, best_score = node, score
        return best

    def find_entities_in_text(self, text: str, limit: int = 3) -> list[str]:
        """Tìm các node xuất hiện trong câu hỏi."""
        text_l = text.lower()
        hits: list[tuple[int, str]] = []
        for node in self.graph.nodes:
            if len(node) < 3:
                continue
            if node.isdigit():
                continue
            if node.lower() in text_l:
                hits.append((len(node), node))
        hits.sort(reverse=True)
        seen: set[str] = set()
        result: list[str] = []
        for _, node in hits:
            if node not in seen:
                seen.add(node)
                result.append(node)
            if len(result) >= limit:
                break
        return result

    def get_neighbors_for_entities(self, entities: list[str], hops: int = 2) -> list[tuple[str, str, str]]:
        all_edges: list[tuple[str, str, str]] = []
        for ent in entities:
            resolved = self.resolve_entity(ent) or ent
            all_edges.extend(self.get_neighbors_within_hops(resolved, hops=hops))
        return list(dict.fromkeys(all_edges))

    def search_edges_by_question(self, question: str, limit: int = 50) -> list[tuple[str, str, str]]:
        """Tìm cạnh liên quan bằng keyword overlap (bổ sung cho BFS)."""
        import re

        words = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
        for alias, canonical in {
            "ev": "electric",
            "evs": "electric",
            "ira": "inflation",
            "zev": "zero",
        }.items():
            if alias in words:
                words.add(canonical)

        scored: list[tuple[int, str, str, str]] = []
        for src, tgt, data in self.graph.edges(data=True):
            rel = data.get("relation", "RELATED_TO")
            blob = f"{src} {rel} {tgt}".lower()
            score = sum(1 for w in words if w in blob)
            if score > 0:
                scored.append((score, src, rel, tgt))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(s, r, t) for _, s, r, t in scored[:limit]]

    def textualize_subgraph(self, edges: list[tuple[str, str, str]]) -> str:
        if not edges:
            return "No relevant information found in the knowledge graph."
        lines = []
        seen = set()
        for src, rel, tgt in edges:
            key = (src, rel, tgt)
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- ({src}, {rel}, {tgt})")
        return "Knowledge Graph facts:\n" + "\n".join(lines)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self.graph)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.graph = nx.node_link_graph(data, directed=True)

    def _short_label(self, name: str, max_len: int = 26) -> str:
        name = name.strip()
        if len(name) <= max_len:
            return name
        return name[: max_len - 1] + "…"

    def _top_hubs(self, n: int = 5) -> list[str]:
        return [node for node, _ in sorted(self.graph.degree, key=lambda x: x[1], reverse=True)[:n]]

    def _ego_union(self, centers: list[str], radius: int = 2) -> tuple[nx.DiGraph, str]:
        """Union of ego-graphs around hub entities."""
        nodes: set[str] = set()
        resolved_centers: list[str] = []
        for center in centers:
            node = self.resolve_entity(center) or center
            if node not in self.graph:
                continue
            resolved_centers.append(node)
            ego = nx.ego_graph(self.graph, node, radius=radius, center=True)
            nodes.update(ego.nodes)
        if not nodes:
            hubs = self._top_hubs(1)
            node = hubs[0]
            ego = nx.ego_graph(self.graph, node, radius=radius, center=True)
            nodes.update(ego.nodes)
            resolved_centers = [node]
        title_centers = ", ".join(resolved_centers[:3])
        if len(resolved_centers) > 3:
            title_centers += ", …"
        return self.graph.subgraph(nodes).copy(), title_centers

    def _layout_graph(self, g: nx.DiGraph, center: str | None = None) -> dict:
        """Layout without scipy (spring_layout uses sparse solver for n >= 500)."""
        degrees = dict(g.degree)
        sorted_nodes = sorted(g.nodes, key=lambda n: degrees[n], reverse=True)
        n = len(sorted_nodes)

        if n <= 120:
            return nx.spring_layout(g, seed=42, k=2.2 / max(n**0.5, 1), iterations=60)

        if center and center in g:
            hops = self._hop_distance_map(g, center)
            hop0 = [node for node in sorted_nodes if hops.get(node, 3) == 0]
            hop1 = [node for node in sorted_nodes if hops.get(node, 3) == 1]
            hop2 = [node for node in sorted_nodes if hops.get(node, 3) == 2]
            hop_rest = [node for node in sorted_nodes if hops.get(node, 3) > 2]
            nlist = [s for s in [hop0, hop1, hop2, hop_rest] if s]
            return nx.shell_layout(g, nlist=nlist)

        n_hubs = min(15, max(5, n // 40))
        n_mid = min(120, n // 3)
        hubs = sorted_nodes[:n_hubs]
        mid = sorted_nodes[n_hubs : n_hubs + n_mid]
        rest = sorted_nodes[n_hubs + n_mid :]
        nlist = [s for s in [hubs, mid, rest] if s]
        return nx.shell_layout(g, nlist=nlist)

    def _hop_distance_map(self, g: nx.DiGraph, center: str) -> dict[str, int]:
        if center not in g:
            return {n: 2 for n in g.nodes}
        undirected = g.to_undirected()
        lengths = nx.single_source_shortest_path_length(undirected, center)
        return {n: lengths.get(n, 3) for n in g.nodes}

    def _render_ego_graph(self, output_path: Path, radius: int = 2) -> Path:
        """Readable ego-graph around key EV-sector hubs."""
        centers = ["US", "Tesla", "Inflation Reduction Act", "China", "Electric Vehicles"]
        g, title_centers = self._ego_union(centers, radius=radius)
        primary = self.resolve_entity(centers[0]) or self._top_hubs(1)[0]
        hops = self._hop_distance_map(g, primary)

        hop_colors = {0: "#E74C3C", 1: "#4A90D9", 2: "#85C1E9"}
        node_colors = [hop_colors.get(hops.get(n, 2), "#BDC3C7") for n in g.nodes]
        node_sizes = [1100 if hops.get(n, 2) == 0 else 650 if hops.get(n, 2) == 1 else 420 for n in g.nodes]
        labels = {n: self._short_label(n) for n in g.nodes if hops.get(n, 2) <= 1 or g.degree(n) >= 3}

        plt.figure(figsize=(18, 14))
        pos = self._layout_graph(g, center=primary)
        nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=node_sizes, alpha=0.92, edgecolors="#2C3E50", linewidths=0.6)
        nx.draw_networkx_labels(g, pos, labels=labels, font_size=7, font_weight="bold")
        nx.draw_networkx_edges(g, pos, edge_color="#7F8C8D", arrows=True, arrowsize=12, alpha=0.45, width=0.9)

        edge_labels = {
            (u, v): d.get("relation", "")
            for u, v, d in g.edges(data=True)
            if hops.get(u, 2) == 0 or hops.get(v, 2) == 0
        }
        if edge_labels:
            nx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels, font_size=5, alpha=0.85)

        plt.title(
            f"US EV Sector — Ego-Graph (2-hop from {title_centers})\n"
            f"{g.number_of_nodes()} nodes · {g.number_of_edges()} edges",
            fontsize=13,
            pad=12,
        )
        legend_handles = [
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=lbl)
            for lbl, c in [("Hub (center)", "#E74C3C"), ("1-hop", "#4A90D9"), ("2-hop", "#85C1E9")]
        ]
        plt.legend(handles=legend_handles, loc="lower left", framealpha=0.9)
        plt.axis("off")
        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close()
        return output_path

    def _render_full_graph(self, output_path: Path) -> Path:
        """Full graph — all nodes, degree-encoded styling (no clutter labels)."""
        g = self.graph
        degrees = dict(g.degree)
        max_deg = max(degrees.values()) if degrees else 1
        node_sizes = [28 + 180 * (degrees[n] / max_deg) ** 0.5 for n in g.nodes]
        node_colors = [degrees[n] for n in g.nodes]

        plt.figure(figsize=(24, 24))
        pos = self._layout_graph(g)
        nodes = nx.draw_networkx_nodes(
            g,
            pos,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.plasma,
            alpha=0.82,
            linewidths=0,
        )
        nx.draw_networkx_edges(g, pos, edge_color="#B0BEC5", alpha=0.06, width=0.25, arrows=False)

        top_labels = {n: self._short_label(n, 20) for n, _ in sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:12]}
        nx.draw_networkx_labels(g, pos, labels=top_labels, font_size=6, font_color="#1A1A1A", font_weight="bold")

        plt.title(
            f"US EV Sector Knowledge Graph — Full View\n"
            f"{g.number_of_nodes()} nodes · {g.number_of_edges()} edges · color/size = degree",
            fontsize=16,
            pad=16,
        )
        if nodes is not None:
            plt.colorbar(nodes, shrink=0.35, label="Node degree", pad=0.02)
        plt.axis("off")
        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close()
        return output_path

    def visualize(self, output_path: Path) -> list[Path]:
        """Export ego-graph (readable) + full graph (all nodes)."""
        ego_path = output_path
        full_path = output_path.with_name(f"{output_path.stem}_full{output_path.suffix}")
        return [self._render_ego_graph(ego_path), self._render_full_graph(full_path)]

    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()
