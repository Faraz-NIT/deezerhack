"""Apply sequence proposals only to the three ordered multi-seed scenarios."""

from evaluate_popularity_subspace import Inputs as RetrievalInputs, main
from gated_playlist_convolution import ACTIVE, METHODS, PAPER


class Inputs(RetrievalInputs):
    methods = METHODS
    reference_papers = PAPER
    comparisons = (("causal_glu", "permuted_glu"), ("causal_glu", "mean_last"), ("causal_glu", "native"))
    active_scenarios = ACTIVE


if __name__ == "__main__":
    main(Inputs, __doc__)
