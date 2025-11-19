import networkx as nx

def get_skill_recommendations(doc):
    # Create a graph
    graph = nx.Graph()

    # Add edges to the graph
    graph.add_edges_from([
        ("Python", "Machine Learning"),
        ("Machine Learning", "Deep Learning"),
        ("Data Science", "Statistics"),
        ("NLP", "Text Preprocessing"),
    ])

    # Initialize an empty set for skills
    skills = set()

    # Check the words in the document and get skill recommendations
    for word in doc['content'].split():
        if word in graph.nodes:
            skills.update(graph.neighbors(word))

    return list(skills)
