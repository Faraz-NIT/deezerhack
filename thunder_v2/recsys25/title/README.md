# Content themes for title-only recommendation

Charolois-Pasqua et al. cluster playlists using their contents, then teach a title encoder to distinguish the resulting themes. Related playlist titles vote on track recommendations. The paper used 200 k-means clusters and excluded groups where the most frequent title represented less than 2% of playlists. [RecSys 2025 paper](https://www.eurecom.fr/publication/8304/download/data-publi-8304.pdf)

The existing Deezer title model already learns a multilingual representation from title-to-content alignment and uses neighbor voting. This experiment changes the supervision by learning discrete content themes. It fits a classification adapter on the frozen multilingual E5 title vectors. The content features are averages of the supplied collaborative track embeddings. They substitute for the paper's language-model track-text features. Both experimental arms use the same frozen E5 checkpoint. The adapted similarity gives equal weight to E5 cosine similarity and similarity between predicted theme distributions.

The 110,000 archived holdout playlist identities are excluded from all donor pools. Candidate scores count track membership in playlists with the 32 closest *distinct other* titles. Excluding the identical title isolates semantic voting. The primary policy adjusts the released R16 top 120 using the difference between the adapted and frozen voting signals. Only title-only queries can change. The score grid includes unchanged R16, and the first 1,500 development playlists select the weight. The next 1,500 playlists, 10,000 fixed playlists, and 5,000 reserve playlists supply the reported comparisons. The inherited E5 encoder used the fixed panel for model selection in its original training. Both arms share that encoder.

The separate catalog experiment searches all 8,249,131 eligible track IDs, compares standalone Recall@100, and counts recovered hidden tracks outside the R16 top 120. It also tests a locked policy that allows one of the retriever's top five songs to replace track 50. The replacement must be absent from R16's top 120. Run the following commands on the prepared Deezer instance.

```bash
python topic_votes.py --root ~/dz --heads /dev/shm/deezer_nonparam_gc/heads --out result
python catalog_votes.py --root ~/dz --heads /dev/shm/deezer_nonparam_gc/heads --model result/topic_adapter.pt --out catalog
python audit.py --folder result --holdout ~/dz/proc/holdout.npz
```

## Deezer results

Of 200 content clusters, 196 met the coherence threshold. The adapter trained on 194,378 donor playlists and predicted the content cluster correctly on 34.0% of 14,916 donor playlists whose title strings were held out from adapter fitting. The most common cluster achieved 1.5%.

The selection panel retained R16 at zero correction. At the prespecified 0.075 correction, topic-conditioned votes improved on the matched plain-E5 correction on all three reporting panels. The adaptation reached 0.227852 on fixed validation and 0.225060 on reserve, against R16’s 0.227868 and 0.225018, respectively. The primary correction based on the difference between voting models had a fixed score of 0.227843, gaining 113 hidden tracks and displacing 127. [Complete metrics](metrics.json) · [Independent raw-label audit](independent_audit.json)

Full-catalog title-only retrieval improved on each reporting panel. Fixed Recall@100 rose from 0.091017 to 0.092407 and reserve Recall@100 rose from 0.095458 to 0.096853. The adapted retriever returned 100 more hidden tracks on fixed and 118 more on reserve. Its correct songs outside R16's top 120 rose from 783 to 794 on fixed and from 435 to 476 on reserve. Selection again chose unchanged R16. The active diagnostic admission recovered 7 and displaced 16 fixed hits, and recovered 0 and displaced 11 reserve hits. [Catalog retrieval and admission](catalog/metrics.json) · [Independent admission verification](catalog/independent_audit.json)
