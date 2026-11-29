"""Compare equal-budget catalog retrieval from the native and retrained song towers."""

from evaluate_popularity_subspace import Inputs as RetrievalInputs,main


class Inputs(RetrievalInputs):
    methods=("native","query_only","joint")
    reference_papers=("https://research.google/pubs/mixed-negative-sampling-for-learning-two-tower-neural-networks-in-recommendations/",)
    comparisons=(("joint","query_only"),("joint","native"),("query_only","native"))


if __name__=="__main__":
    main(Inputs,__doc__)
