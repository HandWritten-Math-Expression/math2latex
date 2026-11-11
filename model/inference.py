"""
Inference module for Math2LaTeX.

Implements:
1. BeamSearchDecoder: Beam search decoder with length penalty normalization
   (Deng et al. ICML 2017 §3, Wu et al. 2016 / GNMT formula).
2. GreedyDecoder: Fast greedy decoding with log-probability / confidence tracking.
3. Generator: Unified interface accepting raw images and returning decoded LaTeX strings.
"""

import math
from typing import List, Dict, Tuple, Optional, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.math2latex import Math2LaTeX
from data.vocab import Vocabulary, PAD_ID, SOS_ID, EOS_ID


class Hypothesis(NamedTuple):
    """A single hypothesis in beam search."""
    tokens: List[int]
    log_prob: float
    score: float  # length-penalized score


def length_penalty(length: int, alpha: float = 0.6) -> float:
    """Computes GNMT-style length penalty (Wu et al. 2016).

    LP(L) = ((5 + L) / 6) ** alpha

    Args:
        length: Sequence length (number of generated tokens).
        alpha: Length penalty factor (0.0 = no penalty, 1.0 = full average).
    """
    if alpha == 0.0 or length <= 0:
        return 1.0
    return ((5.0 + float(length)) / 6.0) ** alpha


class BeamSearchDecoder:
    """Beam search decoder for Math2LaTeX.

    Maintains top-K candidate sequences at each autoregressive step,
    normalizing cumulative log probabilities by length penalty.

    Args:
        model: Trained Math2LaTeX instance.
        beam_size: Number of beams to keep (default 5, matching paper).
        max_decode_len: Maximum tokens to generate (default 200).
        length_penalty_alpha: Alpha parameter for length normalization (default 0.6).
        pad_id: PAD token id.
        sos_id: SOS token id.
        eos_id: EOS token id.
    """

    def __init__(
        self,
        model: Math2LaTeX,
        beam_size: int = 5,
        max_decode_len: int = 200,
        length_penalty_alpha: float = 0.6,
        pad_id: int = PAD_ID,
        sos_id: int = SOS_ID,
        eos_id: int = EOS_ID,
    ):
        self.model = model
        self.beam_size = beam_size
        self.max_decode_len = max_decode_len
        self.alpha = length_penalty_alpha
        self.pad_id = pad_id
        self.sos_id = sos_id
        self.eos_id = eos_id

    @torch.no_grad()
    def decode_sample(
        self,
        image: torch.Tensor,
        width: Optional[int] = None,
        return_all_beams: bool = False,
    ) -> List[Hypothesis]:
        """Runs beam search for a single image sample.

        Args:
            image: Single image tensor of shape (1, H, W) or (1, 1, H, W).
            width: Original unpadded width in pixels.
            return_all_beams: If True, returns all completed beams sorted by score;
                              else returns list containing top hypothesis only.

        Returns:
            List of Hypothesis namedtuples sorted by score descending.
        """
        was_training = self.model.training
        self.model.eval()

        try:
            if image.dim() == 3:
                image = image.unsqueeze(0)  # (1, 1, H, W)
            device = image.device

            widths_tensor = (
                torch.tensor([width], device=device, dtype=torch.long)
                if width is not None
                else None
            )

            # 1. Encode image once -> memory: (1, S, d_model), mask: (1, S) or None
            memory, _, mem_mask = self.model.encode(image, widths=widths_tensor)

            # Initial beam state: [SOS]
            beams: List[Hypothesis] = [
                Hypothesis(tokens=[self.sos_id], log_prob=0.0, score=0.0)
            ]
            completed: List[Hypothesis] = []

            for step in range(self.max_decode_len):
                candidates: List[Hypothesis] = []

                # Prepare batch of current beams for decoder
                # Shape: (B_curr, T_curr)
                beam_seqs = torch.tensor(
                    [b.tokens for b in beams], dtype=torch.long, device=device
                )
                curr_beam_size = len(beams)

                # Expand memory to match number of active beams
                expanded_memory = memory.expand(curr_beam_size, -1, -1)
                expanded_mask = (
                    mem_mask.expand(curr_beam_size, -1)
                    if mem_mask is not None
                    else None
                )

                # Next token logits: (B_curr, vocab_size)
                logits = self.model.decoder.decode_step(
                    beam_seqs,
                    expanded_memory,
                    memory_key_padding_mask=expanded_mask,
                )

                # Block special tokens (<pad>, <sos>)
                logits[:, [self.pad_id, self.sos_id]] = float("-inf")
                log_probs = F.log_softmax(logits, dim=-1)  # (B_curr, vocab_size)

                # Top-K candidate expansion
                # Pick top 2*beam_size across active beams
                topk_log_probs, topk_indices = log_probs.topk(
                    min(self.beam_size * 2, log_probs.size(-1)), dim=-1
                )

                for b_idx, beam in enumerate(beams):
                    for k in range(topk_indices.size(1)):
                        token = topk_indices[b_idx, k].item()
                        lp = topk_log_probs[b_idx, k].item()
                        new_log_prob = beam.log_prob + lp
                        new_tokens = beam.tokens + [token]

                        # Generated length excludes SOS
                        gen_len = len(new_tokens) - 1
                        lp_norm = length_penalty(gen_len, self.alpha)
                        score = new_log_prob / lp_norm

                        cand = Hypothesis(
                            tokens=new_tokens,
                            log_prob=new_log_prob,
                            score=score,
                        )

                        if token == self.eos_id:
                            completed.append(cand)
                        else:
                            candidates.append(cand)

                # Prune active candidates to beam_size
                candidates.sort(key=lambda h: h.score, reverse=True)
                beams = candidates[: self.beam_size]

                # Early stop if we have enough completed hypotheses and
                # the best completed is better than any surviving candidate
                if len(completed) >= self.beam_size:
                    best_completed_score = max(h.score for h in completed)
                    best_active_score = beams[0].score if beams else float("-inf")
                    if best_completed_score >= best_active_score:
                        break

                if not beams:
                    break

            # If no hypothesis completed with EOS, add the best surviving beams
            if not completed:
                completed = beams

            # Sort completed hypotheses by score descending
            completed.sort(key=lambda h: h.score, reverse=True)

            if return_all_beams:
                return completed
            return [completed[0]]

        finally:
            self.model.train(was_training)

    def decode_batch(
        self,
        images: torch.Tensor,
        widths: Optional[torch.Tensor] = None,
    ) -> List[List[int]]:
        """Decodes a batch of images using beam search.

        Args:
            images: Batch tensor of shape (B, 1, H, W).
            widths: Optional (B,) tensor of original widths.

        Returns:
            List of generated token id lists (one per sample, excluding SOS).
        """
        results = []
        B = images.size(0)
        for i in range(B):
            w = widths[i].item() if widths is not None else None
            hyps = self.decode_sample(images[i], width=w)
            best_tokens = hyps[0].tokens
            # Strip initial SOS
            if best_tokens and best_tokens[0] == self.sos_id:
                best_tokens = best_tokens[1:]
            # Strip trailing EOS
            if best_tokens and best_tokens[-1] == self.eos_id:
                best_tokens = best_tokens[:-1]
            results.append(best_tokens)
        return results


class LaTeXGenerator:
    """High-level generator converting image tensors to normalized LaTeX strings.

    Args:
        model: Trained Math2LaTeX model.
        vocab: Vocabulary instance for decoding token IDs.
        beam_size: If > 1, uses beam search; if 1, uses fast greedy decode.
        max_decode_len: Maximum decode length.
        length_penalty_alpha: Length penalty factor.
    """

    def __init__(
        self,
        model: Math2LaTeX,
        vocab: Vocabulary,
        beam_size: int = 5,
        max_decode_len: int = 200,
        length_penalty_alpha: float = 0.6,
    ):
        self.model = model
        self.vocab = vocab
        self.beam_size = beam_size
        self.beam_decoder = (
            BeamSearchDecoder(
                model=model,
                beam_size=beam_size,
                max_decode_len=max_decode_len,
                length_penalty_alpha=length_penalty_alpha,
            )
            if beam_size > 1
            else None
        )
        self.max_decode_len = max_decode_len

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        widths: Optional[torch.Tensor] = None,
    ) -> List[str]:
        """Generates LaTeX strings from a batch of images.

        Args:
            images: Tensor of shape (B, 1, H, W).
            widths: Optional original image widths.

        Returns:
            List of decoded LaTeX strings.
        """
        if self.beam_size > 1 and self.beam_decoder is not None:
            token_id_lists = self.beam_decoder.decode_batch(images, widths=widths)
            return [self.vocab.decode(ids) for ids in token_id_lists]

        # Fast greedy path
        token_tensor = self.model.greedy_decode(
            images, max_len=self.max_decode_len, widths=widths
        )
        decoded = []
        for i in range(token_tensor.size(0)):
            tokens = token_tensor[i].tolist()
            decoded.append(self.vocab.decode(tokens))
        return decoded

