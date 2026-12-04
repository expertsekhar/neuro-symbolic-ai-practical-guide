"""Explainable graph traversal for simple multi-hop reasoning."""
import networkx as nx

def build_graph():
    graph = nx.DiGraph()
    graph.add_edge("sensor_alert", "inspection_required", relation="triggers")
    graph.add_edge("inspection_required", "human_review", relation="requires")
    graph.add_edge("human_review", "release_authorisation", relation="precedes")
    graph.add_edge("training_complete", "operator_qualified", relation="supports")
    return graph

def explain_path(graph, source, target):
    try:
        path = nx.shortest_path(graph, source, target)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {"connected": False, "path": [], "steps": []}
    steps = []
    for left, right in zip(path, path[1:]):
        steps.append({"from": left, "relation": graph[left][right]["relation"], "to": right})
    return {"connected": True, "path": path, "steps": steps}

if __name__ == "__main__":
    print(explain_path(build_graph(), "sensor_alert", "release_authorisation"))
