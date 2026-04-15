import urllib.request
import gzip
import shutil
import random
import os

import numpy as np
import networkx as nx
from networkx.algorithms.community import louvain_communities
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import pandas as pd

from IPython.display import display # Render Pandas tables structures
from adjustText import adjust_text # Prevent overlaping text in graphs

DATASET_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"
TXT_FILE    = "facebook_combined.txt"
SUBGRAPH_SIZE = 200
SEED = 3373 # fixed to maintain consistency and reproducibility thought analyses.


def download_dataset(url: str) -> str: 
    GZ_FILE, _ = urllib.request.urlretrieve(url)
    return GZ_FILE

def extract_dataset(gz_file: str, output_file: str) -> None:
    with gzip.open(gz_file, "rb") as f_in:
        with open(output_file, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)



def load_graph(txt_file: str) -> nx.Graph:
    graph = nx.read_edgelist(txt_file, create_using=nx.Graph(), nodetype=int)
    print(f"Original graph: {graph.number_of_nodes()} nodes | {graph.number_of_edges()} edges")
    return graph

def get_sample_subgraph(graph: nx.Graph, n_nodes: int, seed: int) -> nx.Graph:
    random.seed(seed)
    sampled_nodes = random.sample(list(graph.nodes()), n_nodes)
    subgraph = graph.subgraph(sampled_nodes).copy()
    print(f"Subgraph: {subgraph.number_of_nodes()} nodes | {subgraph.number_of_edges()} edges")
    return subgraph


def plot_graph(graph: nx.Graph, seed: int) -> None:
    pos = nx.spring_layout(graph, seed=seed)

    plt.figure(figsize=(14, 9))
    nx.draw(
        graph, pos,
        with_labels=False,
        node_color="#378ADD",
        node_size=35,
        edge_color="#D3D1C7",
        linewidths=0.5,
        alpha=0.85,
    )
    plt.title(
        f"Induced Subgraph "
        f"({graph.number_of_nodes()} nodes — {graph.number_of_edges()} edges)",
        fontsize=14,
    )
    plt.show()


def compute_communities(graph: nx.Graph, top_n = 10) -> None:
    communities = louvain_communities(graph)
    top_communities = sorted(communities, key=len, reverse=True)[:top_n]
    return top_communities

def display_ncommunities(graph: nx.Graph, communities: list[set], seed: int) -> None:
    """
    Visualise the top-N communities of a graph using distinct colours.

    Nodes that belong to one of the supplied communities are coloured by
    community index via the ``tab10`` colormap. All remaining nodes are drawn
    in a neutral grey at reduced opacity so they provide structural context
    without competing visually with the highlighted communities. A discrete
    colourbar maps each colour to its community label (``C-0``, ``C-1``, …).

    Parameters
    ----------
    graph : nx.Graph
        The full graph to visualise (including nodes outside the communities).
    communities : list[set]
        Ordered list of communities as returned by ``compute_communities``.
        Each element is a set of node IDs belonging to that community.
    seed : int
        Random seed passed to ``nx.spring_layout`` for layout reproducibility.

    Returns
    -------
    None
        The figure is rendered via ``plt.show()`` as a side effect.
    """
    top_n = len(communities)

    node_to_comm = {}
    for i, comm in enumerate(communities):
        for node in comm:
            node_to_comm[node] = i
    

    pos = nx.spring_layout(graph, seed=seed)
    fig, ax = plt.subplots(figsize=(14, 9))
    
    # Nodes outside the communities
    others = [n for n in graph.nodes() if n not in node_to_comm]
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        nodelist=others,
        node_color="#D3D1C7",
        alpha=0.4,
        node_size=50,
    )
 
    # Community nodes — one colour per community index
    community_nodes = list(node_to_comm.keys())
    drawn_nodes = nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        nodelist=community_nodes,
        node_color=[node_to_comm[n] for n in community_nodes],
        vmin=-0.5,
        vmax=top_n - 0.5,
        cmap=ListedColormap(plt.cm.tab10.colors[:top_n]),
        node_size=50,
    )
 
    cbar = fig.colorbar(drawn_nodes, ax=ax, label="Community")
    cbar.set_ticks(range(top_n))
    cbar.set_ticklabels([f"C-{i}" for i in range(top_n)])
 
    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.5, edge_color="#D3D1C7")
 
    ax.set_title("Graph with highlighted top communities")
    ax.axis("off")
    plt.show()


def compute_centrality_metrics(graph: nx.Graph) -> pd.DataFrame:
    degree      = nx.degree_centrality(graph)
    betweenness = nx.betweenness_centrality(graph)
    closeness   = nx.closeness_centrality(graph)
    eigenvector = nx.eigenvector_centrality(graph)

    return pd.DataFrame({
        "node":        list(graph.nodes()),
        "degree":      [degree.get(n)      for n in graph.nodes()],
        "betweenness": [betweenness.get(n) for n in graph.nodes()],
        "closeness":   [closeness.get(n)   for n in graph.nodes()],
        "eigenvector": [eigenvector.get(n) for n in graph.nodes()],
    })

def display_metrics_tables(df: pd.DataFrame, top_n: int = 5) -> None:
    for metric in ["degree", "betweenness", "closeness", "eigenvector"]:
        print(f"\nTop {top_n} by {metric.capitalize()}")
        display(df.sort_values(metric, ascending=False)
                  .head(top_n)[["node", metric]]
                  .round(4).reset_index(drop=True))
        



def get_ego_subgraph(graph: nx.Graph, df: pd.DataFrame, col: str, top_n: int):
    """Given a centrality metric, construct a subgraph for each of the top-n vertices of that metric.
    The result is a subgraph containing the subgraphs of the most influential vertices in the 
    evaluated metric.
    
    Parameters
    ----------
    graph : nx.Graph
        The subgraph containing the nodes to be visualized.
    df: pd.DataFrame
        DataFrame indexed by node IDs containing centrality metrics.
    col : str
        Column name representing the centrality metric.
    top_n : set
        Number representing the top-n largest nodes for the metric in question
    Returns
    -------
    tuple
        graph: subgraph containing only the relevant nodes
        top_nodes: set of nodes with the highest values for the metric
    """
    """Devolve (subgrafo, conjunto de nós top_n) para a ego-network de raio 1."""
    top_nodes = set(df.nlargest(top_n, col)["node"].tolist())
    nodes_to_keep = top_nodes | {
        neighbor
        for n in top_nodes
        for neighbor in graph.neighbors(n)
    }
    return graph.subgraph(nodes_to_keep), top_nodes



# Define a identidade visual dos nós, separando os top_n dos vizinhos.
def node_visual_styles(subgraph, df_indexed, col, top_nodes, global_min, global_max):
    """Generate visual style parameters for nodes in a subgraph.

    Splits nodes into two groups: top-ranked nodes and their neighbors,
    and creates distinct visual styles for each group based on a given
    centrality metric.

    Node size and color are scaled according to the metric values,
    using a shared colormap and global min/max normalization to ensure
    visual consistency.

    Parameters
    ----------
    subgraph : nx.Graph
        The subgraph containing the nodes to be visualized.
    df_indexed : pd.DataFrame
        DataFrame indexed by node IDs containing centrality metrics.
    col : str
        Column name representing the centrality metric.
    top_nodes : set
        Set of top-ranked node IDs.
    global_min : float
        Minimum value of the metric across the full dataset.
    global_max : float
        Maximum value of the metric across the full dataset.

    Returns
    -------
    tuple
        Two dictionaries of drawing parameters:
        (neighbor_style, top_node_style).
    """
    def create_params(nodelist, alpha, linewidths, edgecolors):
        return dict(
            nodelist=nodelist,
            node_size=[df_indexed.loc[n, col] * 3500 + 80 for n in nodelist],
            node_color=[df_indexed.loc[n, col] for n in nodelist],
            cmap=plt.cm.plasma,
            vmin=global_min,
            vmax=global_max,
            alpha=alpha,
            edgecolors=edgecolors,
            linewidths=linewidths,
        )

    top_list   = [n for n in subgraph.nodes() if n in top_nodes]
    neigh_list = [n for n in subgraph.nodes() if n not in top_nodes]

    return (
        create_params(neigh_list, alpha=0.6, linewidths=0.5, edgecolors="#D3D1C7"),  # vizinhos
        create_params(top_list,   alpha=0.9, linewidths=2.5, edgecolors="#888780"),  # top_n
    )

# Rotula os top_n nós da métrica com ID e valor e os reposiciona automaticamente para evitar sobreposição
def draw_node_labels(ax, df, col, top_n, pos): 
    """Draw labels for the top-ranked nodes on a network plot.

    Labels include node ID and the corresponding centrality value.
    Positions are automatically adjusted to minimize overlap using
    the adjustText library, optionally adding arrows to link labels
    to their nodes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where labels will be drawn.
    df : pd.DataFrame
        DataFrame containing node IDs and centrality metrics.
    col : str
        Column name representing the centrality metric.
    top_n : int
        Number of top nodes to label.
    pos : dict
        Dictionary mapping node IDs to (x, y) positions.
    """
    top_nodes = df.nlargest(top_n, col) 
    texts = []
    
    for _, row in top_nodes.iterrows():
        x, y = pos[row["node"]]
        texts.append(ax.text(
            x, y,
            f"#{int(row['node'])} ({row[col]:.3f})",
            fontsize=8,
            fontweight="bold",
            color="#2C2C2A",
            bbox=dict(facecolor="white", edgecolor="#888780", boxstyle="round,pad=0.3", alpha=0.9),
        ))
        
    adjust_text(
        texts,
        ax=ax,
        arrowprops=dict(arrowstyle="->", color="#888780", lw=1.0),
        expand=(2.0, 2.0),
    )


def plot_centrality(graph: nx.Graph, df: pd.DataFrame, col: str, title: str, seed: int, top_n: int = 5) -> None:
    """Plot a centrality-based ego network visualization.

    Extracts a subgraph composed of the top N nodes (based on a given
    centrality metric) and their immediate neighbors, then visualizes
    it using a force-directed layout.

    Nodes are styled according to their centrality values, with
    top-ranked nodes highlighted. A colorbar is included to indicate
    the mapping between color and metric values.

    Parameters
    ----------
    graph : nx.Graph
        The original graph.
    df : pd.DataFrame
        DataFrame containing node centrality metrics.
    col : str
        Column name representing the centrality metric.
    title : str
        Title of the plot.
    seed : int
        Random seed for layout reproducibility.
    top_n : int, optional
        Number of top nodes to include in the ego network (default is 5).
    """
    
    subgraph, top_nodes = get_ego_subgraph(graph, df, col, top_n)

    pos = nx.spring_layout(subgraph, seed=seed)
    metrics_by_node = df.set_index("node")
    
    global_min, global_max = df[col].min(), df[col].max()

    neighbor_style, top_style = node_visual_styles(
        subgraph, metrics_by_node, col, top_nodes, global_min, global_max
    ) 

    fig, ax = plt.subplots(figsize=(14, 9))
    
    nx.draw_networkx_edges(subgraph, pos, ax=ax, edge_color="#D3D1C7", alpha=0.5)
    nx.draw_networkx_nodes(subgraph, pos, ax=ax, **neighbor_style)
    
    nodes = nx.draw_networkx_nodes(subgraph, pos, ax=ax, **top_style)

    draw_node_labels(ax, df, col, top_n, pos)
    
    plt.colorbar(nodes, ax=ax, shrink=0.6, label="Centrality value")
    ax.set_title(title, fontsize=15, pad=14)
    ax.axis("off")
    plt.show()




def main():
    if not os.path.exists(TXT_FILE):
        gz_file = download_dataset(DATASET_URL)
        extract_dataset(gz_file, TXT_FILE)

    G_original = load_graph(TXT_FILE)
    G = get_sample_subgraph(G_original, SUBGRAPH_SIZE, SEED)
    # visualize the induced subgraph
    plot_graph(G, SEED)

    # compute and visualize top-n communities 
    comm = compute_communities(G)
    display_ncommunities(G, comm, SEED)

    # compute and visualize the centrality metrics
    df_metrics = compute_centrality_metrics(G)
    display_metrics_tables(df_metrics, top_n=5)
    #print(df_metrics.nlargest(5, "degree"))
    plot_centrality(G, df_metrics, "degree",      "Degree Centrality",      SEED)
    plot_centrality(G, df_metrics, "betweenness", "Betweenness Centrality", SEED)
    plot_centrality(G, df_metrics, "closeness",   "Closeness Centrality",   SEED)
    plot_centrality(G, df_metrics, "eigenvector",   "Eigenvector Centrality",   SEED)


main()
