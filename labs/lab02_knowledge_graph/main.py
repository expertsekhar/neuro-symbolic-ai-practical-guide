import networkx as nx

graph = nx.DiGraph()
graph.add_edge("Neuro-Symbolic AI", "Neural Model", relation="combines")
graph.add_edge("Neuro-Symbolic AI", "Symbolic Reasoner", relation="combines")
graph.add_edge("Symbolic Reasoner", "Business Rule", relation="applies")
graph.add_edge("Neural Model", "Prediction", relation="produces")

for source, target, data in graph.edges(data=True):
    print(f"{source} --{data['relation']}--> {target}")

print("Nodes:", graph.number_of_nodes(), "Edges:", graph.number_of_edges())
