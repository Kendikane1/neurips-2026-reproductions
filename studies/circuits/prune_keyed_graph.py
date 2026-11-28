"""Run the authors' pruning CLI, retaining edge keys even in a graph without parallel edges."""
from functools import partial
from unittest.mock import patch

import networkx as nx
from prune_intervention_graphs import main


if __name__ == '__main__':
    # The upstream loop calls G.edges(keys=True), which requires a MultiDiGraph.
    with patch.object(nx, 'read_graphml', partial(nx.read_graphml, force_multigraph=True)):
        main()
