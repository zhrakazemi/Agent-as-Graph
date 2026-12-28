"""Represent the two disjoint node sets and tool ownership edges (§3.1)."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class Node:
    """Store a node with its executable agent and public retrieval text.

    Attributes
    ----------
    owner : str
        Server key. On a tool this encodes its unique outgoing ownership edge.
    kind : {"agent", "tool"}
        Partition of the bipartite graph.
    name, description : str
        Only these fields contribute to the dense index.
    """

    owner: str
    kind: Literal["agent", "tool"]
    name: str
    description: str = ""

    @property
    def text(self) -> str:
        """Return the index text without schema, owner metadata or annotations."""
        return f"{self.name} {self.description}".strip()


@dataclass(frozen=True)
class Catalog:
    """Store agents first, followed by tools in stable catalog order."""

    agents: tuple[Node, ...]
    tools: tuple[Node, ...]

    def __post_init__(self) -> None:
        """Check identifiers, partitions, and ownership referential integrity."""
        servers = {node.owner for node in self.agents}
        if not servers or len(servers) != len(self.agents) or "" in servers:
            raise ValueError("Expected distinct nonempty server identifiers")
        if any(node.kind != "agent" for node in self.agents):
            raise ValueError("Invalid agent partition")
        if any(t.owner not in servers or t.kind != "tool" or not t.name for t in self.tools):
            raise ValueError("Invalid tool or ownership edge")
        if len({(t.owner, t.name) for t in self.tools}) != len(self.tools):
            raise ValueError("Duplicate tool within a server")

    @property
    def owners(self) -> dict[str, set[str]]:
        """Return every possible parent for each unqualified annotation name."""
        index = defaultdict(set)
        for t in self.tools:
            index[t.name].add(t.owner)
        return dict(index)

    @classmethod
    def load(cls, path: Path) -> "Catalog":
        """Read the static LiveMCPTool manifest without running its commands.

        Parameters
        ----------
        path : Path
            Path to original_tools.json or a compatible manifest.

        Returns
        -------
        Catalog
            Nodes and their implicit adjacency lists.
        """
        agents, tools = [], []
        for record in json.loads(path.read_text(encoding="utf-8")):
            for server, spec in record["tools"].items():
                agents.append(Node(server, "agent", record["name"], record["description"] or ""))
                for item in spec["tools"]:
                    tools.append(Node(server, "tool", item["name"], item.get("description") or ""))
        return cls(tuple(agents), tuple(tools))
