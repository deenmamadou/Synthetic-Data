"""
Text normalization utilities for consistent comparison.

Normalizes both reference transcripts and ASR hypotheses to a canonical form
before computing WER/CER.
"""

import re
import unicodedata
from typing import Optional


class TextNormalizer:
    """
    Normalizes text to a canonical form for fair comparison.
    
    Applied to both reference transcript and ASR hypothesis before
    computing alignment metrics.
    """
    
    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        normalize_whitespace: bool = True,
        normalize_unicode: bool = True,
        expand_contractions: bool = False,
        remove_disfluencies: bool = False,
    ):
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.normalize_whitespace = normalize_whitespace
        self.normalize_unicode = normalize_unicode
        self.expand_contractions = expand_contractions
        self.remove_disfluencies = remove_disfluencies
        
        self._punctuation_pattern = re.compile(r"[^\w\s]", re.UNICODE)
        self._whitespace_pattern = re.compile(r"\s+")
        
        self._contractions = {
            "won't": "will not",
            "can't": "cannot",
            "n't": " not",
            "'re": " are",
            "'s": " is",
            "'d": " would",
            "'ll": " will",
            "'ve": " have",
            "'m": " am",
        }
        
        self._disfluencies = {
            "um", "uh", "er", "ah", "hmm", "mm", "mhm",
            "uh-huh", "mm-hmm", "uh huh", "mm hmm",
        }
    
    def normalize(self, text: str) -> str:
        """
        Apply all normalization steps to text.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text
        """
        if not text:
            return ""
        
        result = text
        
        if self.normalize_unicode:
            result = self._normalize_unicode(result)
        
        if self.expand_contractions:
            result = self._expand_contractions(result)
        
        if self.lowercase:
            result = result.lower()
        
        if self.remove_disfluencies:
            result = self._remove_disfluencies(result)
        
        if self.remove_punctuation:
            result = self._remove_punctuation(result)
        
        if self.normalize_whitespace:
            result = self._normalize_whitespace(result)
        
        return result.strip()
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode to NFC form and handle special characters."""
        text = unicodedata.normalize("NFC", text)
        
        replacements = {
            "\u2019": "'",  # Right single quote -> apostrophe
            "\u2018": "'",  # Left single quote -> apostrophe
            "\u201c": '"',  # Left double quote
            "\u201d": '"',  # Right double quote
            "\u2014": "-",  # Em dash
            "\u2013": "-",  # En dash
            "\u2026": "...",  # Ellipsis
            "\u00a0": " ",  # Non-breaking space
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def _expand_contractions(self, text: str) -> str:
        """Expand common contractions."""
        result = text.lower()
        for contraction, expansion in self._contractions.items():
            result = result.replace(contraction, expansion)
        return result
    
    def _remove_punctuation(self, text: str) -> str:
        """Remove punctuation marks."""
        return self._punctuation_pattern.sub(" ", text)
    
    def _normalize_whitespace(self, text: str) -> str:
        """Collapse multiple whitespace to single space."""
        return self._whitespace_pattern.sub(" ", text)
    
    def _remove_disfluencies(self, text: str) -> str:
        """Remove common disfluency markers."""
        words = text.split()
        filtered = [w for w in words if w.lower() not in self._disfluencies]
        return " ".join(filtered)
    
    def normalize_for_wer(self, text: str) -> str:
        """
        Normalize specifically for WER computation.
        
        More aggressive normalization to focus on content match.
        """
        normalizer = TextNormalizer(
            lowercase=True,
            remove_punctuation=True,
            normalize_whitespace=True,
            normalize_unicode=True,
            expand_contractions=True,
            remove_disfluencies=True,
        )
        return normalizer.normalize(text)


def normalize_for_comparison(
    reference: str,
    hypothesis: str,
    normalizer: Optional[TextNormalizer] = None,
) -> tuple[str, str]:
    """
    Normalize both reference and hypothesis for fair comparison.
    
    Args:
        reference: Ground truth transcript
        hypothesis: ASR output
        normalizer: Optional custom normalizer
        
    Returns:
        Tuple of (normalized_reference, normalized_hypothesis)
    """
    if normalizer is None:
        normalizer = TextNormalizer()
    
    return normalizer.normalize(reference), normalizer.normalize(hypothesis)
