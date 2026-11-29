"""Collaborative-only FM-Transformer experiment for the ensemble ranker."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace


DEFAULT_PLAYLISTS = 200_000
DEFAULT_EPOCHS = 3
DEFAULT_BATCH_SIZE = 128


def build_transformer(catalog, matrix, validation, args):
    """Train or load the FM-Transformer and score the existing shortlist.

    The supplied matrix is the ordered retrieval graph, which excludes both
    ranker training and validation queries. Audio is reserved for its own
    comparison so the two experiments can be measured independently.
    """
    if catalog.collaborative is None:
        raise ValueError("The Transformer experiment requires collaborative embeddings.")

    from .fm_transformer import TransformerSource, train

    output = Path(args.output) / "transformer"
    options = SimpleNamespace(
        threads=args.threads,
        seed=args.seed,
        output=output,
        transformer_checkpoint=getattr(args, "transformer_checkpoint", None),
        transformer_playlists=getattr(args, "transformer_playlists", None) or DEFAULT_PLAYLISTS,
        transformer_epochs=getattr(args, "transformer_epochs", None) or DEFAULT_EPOCHS,
        transformer_batch_size=getattr(args, "transformer_batch_size", None) or DEFAULT_BATCH_SIZE,
    )
    if min(options.transformer_playlists, options.transformer_epochs, options.transformer_batch_size) < 1:
        raise ValueError("Transformer playlist count, epoch count and batch size must be positive.")

    output.mkdir(parents=True, exist_ok=True)
    collaborative_catalog = replace(catalog, audio=None)
    model, inputs, training = train(collaborative_catalog, matrix, validation, options)
    source = TransformerSource(model, inputs, options.threads, retrieve_candidates=False)
    checkpoint = options.transformer_checkpoint or (output / "fm_transformer.pt")
    return source, {
        "training": training,
        "checkpoint": str(checkpoint),
        "checkpoint_loaded": options.transformer_checkpoint is not None,
        "rerank_only": True,
        "audio_embeddings_used": False,
    }
