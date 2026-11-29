# A blinded comparison for the next leaderboard candidate

1. Register a single challenger before scoring it. Record the parent and challenger hashes, candidate sources, fixed inference settings, metric code, and whether every downloadable embedding or pretrained model shares the same inputs between the two arms. Compare their final 50 tracks, including any fallback. Use development playlists for trying variants.

2. Reserve playlist identities before fitting either pipeline. Keep every copy of a playlist identity out of all learned components, nearest-playlist donors, pseudo-labels, threshold selection and early stopping for this comparison. Group known copies of substantially identical playlists where possible. Give each identity one mask drawn from the six official scenarios and preserve the official mixture. Keep all distinct hidden tracks in the recall denominator, including tracks the candidate generator cannot retrieve. Record row and masking-seed hashes independently of candidate predictions.

3. If the current deployed ancestor already trained on the available playlists, a new mask on those identities measures robustness to masking. For an identity-blind comparison, reserve new raw playlists and refit exposed components, or use an organizer-held set. Public results and previously evaluated validation, reserve, or remasked rows cannot serve as a new blind panel.

4. Save the two completed rankings before revealing any hidden labels. Compute each playlist's NDCG@50 and Recall@50, average each metric across the official scenario proportions, then take their harmonic mean. Also report arithmetic means under the panel's actual scenario mix. Report gains and losses in correct top-50 membership and a playlist-paired, scenario-stratified interval for the harmonic difference. Report title-only and long-hidden-playlist outcomes as diagnostics.

5. Declare the decision in advance. A positive lower confidence bound for the primary harmonic difference supports an improvement. A difference of 0.001 is one whole public display increment. Record whether the point estimate and interval clear each target separately. A smaller gain can still change a rounded score when the incumbent is near a bin boundary. The 0.26 target applies to the organizer's score.

6. Once scores from a panel have informed a model change, use an unused panel for the next decision. If many comparisons must share a panel, predeclare their number and adjust interval coverage for the family. Use the public portal's rounded metrics only for the separate organizer result.
