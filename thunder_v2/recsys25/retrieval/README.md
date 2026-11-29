# Session-conditioned filtering for Deezer track retrieval

Li and Zhang's MDSBR refines pretrained modalities using diffusion, session-dependent filters and a cross-modal alignment objective. This experiment isolates the session-dependent filtering idea. Deezer supplies collaborative and audio features for each track. [RecSys 2025 accepted paper](https://recsys.acm.org/recsys25/accepted-contributions/) · [MDSBR](https://doi.org/10.1145/3705328.3748061)

Each track has a 256-dimensional retrieval key formed by concatenating its unit-normalized collaborative vector and 128-dimensional audio PCA vector. A small neural network weights the features of each visible seed track. The conditional model sees the seed and the average embedding of the visible playlist. The control sees the same seed and a zero vector in the context input. Identical linear projections pool the filtered seeds into playlist queries in both architectures, with weights learned separately for each arm. Both arms start from the same parameters and receive the same minibatches and optimizer updates. The key vectors stay frozen.

Training uses four fresh masks per playlist on 32,768 randomly drawn donor playlists. All 110,000 original evaluation playlist identities are excluded from the donor draw. Full-catalog inference scores 8,249,131 metadata tracks in blocks, removes visible seeds, takes the top 152 by FP16 matrix multiplication in each block and refines the winners in FP32 for the final top 120. Title-only queries retain the R16 top 50.

A single boosted classifier learns the distinction between 12 outside offers and the ten incumbent tracks at ranks 41–50. The fit uses both arms' candidate examples from original rows 60,000–61,999. Conditional-arm validation on rows 62,000–63,499 selects the required replacement margin, with the option of keeping the previous ranking. Confirmation uses 63,500–64,999, fixed validation uses 0–9,999, and reserve uses 65,000–69,999. Track membership gains and losses are measured against exact R16 listings.

To replay on the instance that has the input arrays and saved R16 rankings, use a new output directory.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python3 denoise.py --out /dev/shm/mdsbr_trial
python3 audit.py --holdout ~/dz/proc/holdout.npz --run /dev/shm/mdsbr_trial
```

## Measured outcome

On the fixed playlists with visible catalog seeds, conditional filtering reached **0.028472 Recall@120** against **0.028812** for the static filter. It retrieved 654 correct tracks absent from the static source, while the static source retrieved 698 correct tracks absent from the conditional source. The 95% paired bootstrap interval for their recall difference was −0.000745 to +0.000065. Reserve Recall@120 was 0.029094 against 0.029163.

Development selected zero admissions. A prespecified active margin of 0.05 would replace a track on 27 fixed playlists, gaining five correct tracks and displacing seven. This lowered the fixed harmonic score from 0.227868 to 0.227860. On reserve it gained three and displaced four. R16 kept the existing rankings. [Scored experiments](metrics.json) · [Independent verification](independent_audit.json)
