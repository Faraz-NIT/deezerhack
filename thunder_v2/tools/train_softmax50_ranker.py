"""Compare KDD 2025 SoftmaxLoss@50 and multi-positive softmax on Deezer slates."""

from functools import partial
import json

import torch

from train_top50_ranker import FIT, argument_parser, run


def slate_loss(scores, positives, valid, lengths, scenario, ideal, weights, *, alpha, tau, threshold_tau, center_logits=False):
    """Average the paper's positive-pair objective per playlist for macro metrics.

    Eq. 3.5 / Algorithm C.1 of Yang et al. (2025), doi:10.1145/3711896.3736866.
    Re-estimate the kth score on the complete valid reranking slate each update.
    As in the implementation the quantile is a fixed target and the sigmoid
    positive weight is differentiable. All slate negatives replace sampling.
    """
    del lengths, ideal
    if center_logits:
        # Ranking ignores a common score shift. Centering removes gradients in
        # that direction when the quantile is held fixed in the backward pass.
        row_mean = scores.masked_fill(~valid, 0).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        scores = scores - row_mean
    positive = positives.bool() & valid
    negative = valid & ~positive
    logits = scores.float() / tau
    missing = torch.finfo(logits.dtype).min
    negative_pool = logits.masked_fill(~negative, missing).logsumexp(dim=1, keepdim=True)
    valid_pool = logits.masked_fill(~valid, missing).logsumexp(dim=1, keepdim=True)
    quantile_rank = valid.sum(dim=1, keepdim=True).clamp(1, 50) - 1
    with torch.no_grad():
        best = scores.masked_fill(~valid, missing).topk(50, dim=1).values
        quantile = best.gather(1, quantile_rank)
        quantile = torch.where(valid.any(dim=1, keepdim=True), quantile, 0)
    gate = ((scores - quantile) / threshold_tau).sigmoid()
    top50_terms = torch.where(positive & negative.any(dim=1, keepdim=True), gate * (negative_pool - logits), 0)
    full_terms = torch.where(positive, valid_pool - logits, 0)
    terms = alpha * top50_terms + (1 - alpha) * full_terms
    return (terms.sum(dim=1) / positive.sum(dim=1).clamp_min(1) * weights[scenario]).mean()


def main():
    parser = argument_parser()
    parser.description = __doc__
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--threshold-tau", type=float, default=0.8)
    parser.add_argument("--center-logits", action="store_true")
    args = parser.parse_args()
    if not (0 < args.fit <= len(FIT) and 50 <= args.head <= 600 and 0 <= args.alpha <= 1
            and min(args.batch, args.epochs, args.threads, args.tau, args.threshold_tau) > 0):
        parser.error("Invalid loss settings, fit size, slate size, batch or epoch count.")
    loss = partial(slate_loss, alpha=args.alpha, tau=args.tau, threshold_tau=args.threshold_tau,
                   center_logits=args.center_logits)
    result = run(args, loss_fn=loss)
    result["objective"] = {"alpha": args.alpha, "tau": args.tau, "threshold_tau": args.threshold_tau,
                           "center_logits": args.center_logits,
                           "paper": "https://doi.org/10.1145/3711896.3736866", "quantile": "exact reranking slate"}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
