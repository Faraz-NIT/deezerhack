"""Compare the native and trained fresh-view retrievers at the same candidate and action budget."""

from evaluate_popularity_subspace import Inputs as RetrievalInputs, main
from fresh_mask_transformer import METHODS, PAPERS


class Inputs(RetrievalInputs):
    methods = METHODS
    reference_papers = PAPERS
    comparisons = (("fresh_two_views", "fixed_replay"), ("fresh_two_views", "native"), ("fixed_replay", "native"))


if __name__ == "__main__":
    main(Inputs, __doc__)
