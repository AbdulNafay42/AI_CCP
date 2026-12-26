"""Things shared by all search algorithms."""
from dataclasses import dataclass, field

TREE_LIMIT = 40  # only the first few expanded nodes are kept, for drawing


class Node:
    __slots__ = ("state", "parent", "action", "cost", "depth")

    def __init__(self, state, parent=None, action=None, cost=0):
        self.state, self.parent, self.action, self.cost = state, parent, action, cost
        self.depth = parent.depth + 1 if parent else 0


@dataclass
class Result:
    status: str = "no solution"   # "solved", "no solution", "cutoff" or "node limit"
    path: list = field(default_factory=list)      # states from start to goal
    actions: list = field(default_factory=list)
    cost: int = 0
    expanded: int = 0
    generated: int = 1
    max_frontier: int = 1
    tree: list = field(default_factory=list)      # (node, parent) pairs, expansion order

    def solve(self, node):
        self.status, self.cost = "solved", node.cost
        while node:
            self.path.append(node.state)
            if node.action:
                self.actions.append(node.action)
            node = node.parent
        self.path.reverse()
        self.actions.reverse()
        return self

    def record(self, node):
        self.expanded += 1
        if len(self.tree) < TREE_LIMIT:
            self.tree.append((node, node.parent))
