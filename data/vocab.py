"""
Vocabulary for Math2LaTeX.

Builds a token vocabulary from normalized LaTeX training labels.
Handles special tokens (SOS, EOS, PAD, UNK) and provides
encode (tokens → ids) and decode (ids → tokens) methods.
"""

import json
import os
import logging
from typing import List, Dict, Optional
from collections import Counter

from data.normalize_latex import tokenize_latex, normalize_latex

logger = logging.getLogger(__name__)

# Special tokens
PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

# Reserve IDs for special tokens
PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3


class Vocabulary:
    """Token vocabulary for LaTeX sequences.
    
    Attributes:
        token2id: Dict mapping token string to integer ID.
        id2token: Dict mapping integer ID to token string.
        size: Total vocabulary size including special tokens.
    """
    
    def __init__(self):
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self.size: int = 0
        
        # Initialize with special tokens
        for token in SPECIAL_TOKENS:
            self._add_token(token)
    
    def _add_token(self, token: str) -> int:
        """Add a token to the vocabulary. Returns its ID."""
        if token not in self.token2id:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx] = token
            self.size = len(self.token2id)
        return self.token2id[token]
    
    @classmethod
    def build_from_labels(
        cls,
        labels: List[str],
        min_freq: int = 1,
        normalize: bool = True,
    ) -> "Vocabulary":
        """Build vocabulary from a list of LaTeX label strings.
        
        Args:
            labels: List of raw LaTeX strings (from training set).
            min_freq: Minimum frequency for a token to be included.
                      Tokens below this threshold map to <unk>.
            normalize: Whether to normalize labels before tokenizing.
            
        Returns:
            Vocabulary instance.
        """
        vocab = cls()
        counter = Counter()
        
        for label in labels:
            if normalize:
                label = normalize_latex(label)
            tokens = tokenize_latex(label)
            counter.update(tokens)
        
        # Add tokens sorted by frequency (most common first) for reproducibility
        for token, freq in counter.most_common():
            if freq >= min_freq:
                vocab._add_token(token)
        
        n_dropped = sum(1 for _, f in counter.items() if f < min_freq)
        logger.info(
            f"Built vocabulary: {vocab.size} tokens "
            f"({n_dropped} dropped below min_freq={min_freq})"
        )
        
        return vocab
    
    def encode(
        self,
        latex: str,
        add_sos: bool = True,
        add_eos: bool = True,
        normalize: bool = True,
    ) -> List[int]:
        """Encode a LaTeX string into a list of token IDs.
        
        Args:
            latex: Raw LaTeX string.
            add_sos: Prepend SOS token.
            add_eos: Append EOS token.
            normalize: Whether to normalize before tokenizing.
            
        Returns:
            List of integer token IDs.
        """
        if normalize:
            latex = normalize_latex(latex)
        
        tokens = tokenize_latex(latex)
        ids = []
        
        if add_sos:
            ids.append(SOS_ID)
        
        for token in tokens:
            ids.append(self.token2id.get(token, UNK_ID))
        
        if add_eos:
            ids.append(EOS_ID)
        
        return ids
    
    def decode(
        self,
        ids: List[int],
        strip_special: bool = True,
    ) -> str:
        """Decode a list of token IDs back to a LaTeX string.
        
        Args:
            ids: List of integer token IDs.
            strip_special: Remove SOS, EOS, PAD tokens from output.
            
        Returns:
            Decoded LaTeX string.
        """
        tokens = []
        for idx in ids:
            token = self.id2token.get(idx, UNK_TOKEN)
            if strip_special and token in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN):
                if token == EOS_TOKEN:
                    break  # Stop at EOS
                continue
            tokens.append(token)
        
        return " ".join(tokens)
    
    def save(self, filepath: str) -> None:
        """Save vocabulary to a JSON file."""
        data = {
            "token2id": self.token2id,
            "size": self.size,
        }
        dir_name = os.path.dirname(filepath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Vocabulary saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> "Vocabulary":
        """Load vocabulary from a JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        
        vocab = cls()
        vocab.token2id = data["token2id"]
        vocab.id2token = {int(v): k for k, v in vocab.token2id.items()}
        vocab.size = len(vocab.token2id)
        
        logger.info(f"Vocabulary loaded from {filepath}: {vocab.size} tokens")
        return vocab
    
    def __len__(self) -> int:
        return self.size
    
    def __repr__(self) -> str:
        return f"Vocabulary(size={self.size})"
