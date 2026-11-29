"""Run the published RecGPT checkpoint against an existing track shortlist."""

from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


TOKENS_PER_TRACK = 4
TEXT_DIM = 768
PADDING_ID = 15360


class RecGPT:
    def __init__(self, assets: Path, device: str):
        from transformers import AutoModel, AutoTokenizer, GPT2Config

        assets = assets.resolve()
        upstream = assets / "upstream"
        weights = assets / "recgpt_layer_3_weight.pt"
        quantizer_weights = upstream / "vae_ckpt" / "vae_len4_fsq88865_ep90.pt"
        text_model = assets / "mpnet"
        for path in (upstream / "model.py", weights, quantizer_weights, text_model / "model.safetensors"):
            if not path.is_file():
                raise FileNotFoundError(f"Missing RecGPT asset: {path}")

        sys.path.insert(0, str(upstream))
        try:
            backbone = import_module("modeling_gpt2_rec").GPT2Model
            recommendation_model = import_module("model").GPT4RecModel
            quantizer = import_module("utils.fsq").FSQ
        finally:
            sys.path.pop(0)

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model, local_files_only=True)
        self.text_encoder = AutoModel.from_pretrained(text_model, local_files_only=True, use_safetensors=True)
        self.text_encoder.to(self.device).eval()
        self.quantizer = quantizer(dim=TEXT_DIM // TOKENS_PER_TRACK)
        state = torch.load(quantizer_weights, map_location="cpu", weights_only=True)
        prefix = "quantizer."
        self.quantizer.load_state_dict({name.removeprefix(prefix): tensor for name, tensor in state.items()
                                        if name.startswith(prefix)})
        self.quantizer.to(self.device).eval()
        self.model = recommendation_model(SimpleNamespace(num_items=0, n_embed=TEXT_DIM),
                                          backbone(GPT2Config(n_layer=3)))
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        if batch_size < 1:
            raise ValueError("RecGPT text batch size must be positive.")
        embeddings = np.empty((len(texts), TEXT_DIM), dtype=np.float32)
        codes = np.empty((len(texts), TOKENS_PER_TRACK), dtype=np.uint16)
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            encoded = self.tokenizer(texts[start:end], padding=True, truncation=True,
                                     max_length=64, return_tensors="pt").to(self.device)
            hidden = self.text_encoder(**encoded).last_hidden_state
            mask = encoded.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vectors = F.normalize(pooled.float(), dim=1)
            # The released item encoder reshapes a pooled vector into four 192-dimensional slices.
            _, indices = self.quantizer(vectors.reshape(-1, TOKENS_PER_TRACK, TEXT_DIM // TOKENS_PER_TRACK))
            embeddings[start:end] = vectors.cpu().numpy()
            codes[start:end] = indices.cpu().numpy()
        return embeddings, codes

    @torch.inference_mode()
    def log_probs(self, embeddings: np.ndarray, codes: np.ndarray) -> np.ndarray:
        count = len(embeddings)
        if not 1 <= count <= self.model.gpt2model.config.n_positions // TOKENS_PER_TRACK:
            raise ValueError("RecGPT requires at least one track and a context within its position limit.")
        if embeddings.shape != (count, TEXT_DIM) or codes.shape != (count, TOKENS_PER_TRACK):
            raise ValueError("RecGPT context embeddings and four-token item codes must have matching rows.")
        if np.any(codes < 0) or np.any(codes >= PADDING_ID):
            raise ValueError("RecGPT item codes must be in the pretrained FSQ vocabulary.")

        token_ids = torch.as_tensor(codes.astype(np.int64, copy=False), device=self.device).reshape(1, -1)
        chunks = torch.as_tensor(embeddings, dtype=torch.float32, device=self.device).reshape(1, count * TOKENS_PER_TRACK, -1)
        auxiliary = self.model.norm_aux(self.model.linear_layer(chunks))
        states = self.model.forward_gpt(token_ids, auxiliary, use_cache=False).last_hidden_state
        logits = self.model.pred_head(states[0, -TOKENS_PER_TRACK:]).float()
        return logits.log_softmax(dim=-1).cpu().numpy()
