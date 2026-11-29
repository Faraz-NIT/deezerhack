# Prospective replication of the frozen two-seed model

This test replays the previously fitted two-seed ranker on 7,000 additional reserved playlists. The primary comparison is against the ordinary standalone ranker used in the preceding fresh-cohort study. The secondary benchmarks are the previously frozen ALS/artist equal-probability blend and the previously fitted single-seed model.

The cohort excludes the 22,800 aliases reserved by earlier fresh-cohort studies and all 10,500 aliases used in the preceding model's fit, selection and two reporting sets. The eligible roster comes from archived holdout positions 80,000 through 109,999. The sampling seed, primary metric and inference method are fixed before model inference. The six scenario counts exactly match the official counts. Every playlist gets a different masking scenario from its archived one and contributes its complete set of novel hidden tracks to scoring.

The pair model uses its original 0.25 blending weight and the single-seed control uses its original 0.75. The combined baseline uses its original 0.5 probability mixture on shared candidates and its combined probability on additional candidates. The replay validates the booster hashes and the identity and size of the donor gallery. Both candidate pipelines must independently produce the same ordinary top 50 on all 7,000 queries.

The scoring step begins after both sets of final predictions have been written and hashed. It verifies the identity exclusions and reconstructs the full song set for each query from a separate copy of the original holdout. It reports NDCG@50, Recall@50, their harmonic mean, source proposal hits and incoming versus displaced correct tracks. Confidence intervals use 4,000 paired playlist bootstrap draws stratified by scenario. The reported fraction of positive bootstrap differences is a sample-based stability measurement.

[Original trained model and weights](../fresh/run/lock.json) · [Previous fresh-cohort evaluation](../fresh/run/metrics.json)
