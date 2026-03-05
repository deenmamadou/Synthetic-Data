"""
Transcript validation (Stage 0).

Fast, text-only validation of transcripts against style rules.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class StyleViolation:
    """A single style rule violation."""
    rule: str
    message: str
    span: Optional[tuple[int, int]] = None
    severity: str = "medium"


@dataclass
class TranscriptValidationResult:
    """Result of transcript validation."""
    file_id: str
    original_text: str
    normalized_text: str
    style_pass: bool
    text_quality_score: float
    violations: list[StyleViolation] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)


class TranscriptValidator:
    """
    Validates transcripts against configurable style rules.
    
    Stage 0 of the QA pipeline - runs before audio processing.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize validator with style rules.
        
        Args:
            config_path: Path to style_rules.yaml (uses default if None)
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "style_rules.yaml"
        
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Pre-compile regex patterns for efficiency."""
        self._forbidden_patterns = []
        for item in self.config.get("forbidden_patterns", []):
            self._forbidden_patterns.append({
                "pattern": re.compile(item["pattern"]),
                "message": item["message"],
            })
        
        chars = self.config.get("characters", {})
        if chars.get("allowed_pattern"):
            self._allowed_chars_pattern = re.compile(chars["allowed_pattern"])
        else:
            self._allowed_chars_pattern = None
    
    def validate(self, text: str, file_id: str = "") -> TranscriptValidationResult:
        """
        Validate a transcript against all style rules.
        
        Args:
            text: Transcript text to validate
            file_id: Identifier for the file
            
        Returns:
            TranscriptValidationResult with pass/fail and violations
        """
        violations = []
        error_codes = []
        
        violations.extend(self._check_whitespace(text))
        violations.extend(self._check_length(text))
        violations.extend(self._check_characters(text))
        violations.extend(self._check_forbidden_patterns(text))
        violations.extend(self._check_punctuation(text))
        violations.extend(self._check_casing(text))
        violations.extend(self._check_repetition(text))
        
        for v in violations:
            code = f"TEXT_{v.rule.upper().replace(' ', '_')}"
            if code not in error_codes:
                error_codes.append(code)
        
        style_pass = len([v for v in violations if v.severity in ("high", "critical")]) == 0
        
        score = self._compute_quality_score(text, violations)
        
        normalized = self._normalize_text(text)
        
        return TranscriptValidationResult(
            file_id=file_id,
            original_text=text,
            normalized_text=normalized,
            style_pass=style_pass,
            text_quality_score=score,
            violations=violations,
            error_codes=error_codes,
        )
    
    def _check_whitespace(self, text: str) -> list[StyleViolation]:
        """Check whitespace rules."""
        violations = []
        ws_config = self.config.get("whitespace", {})
        
        if ws_config.get("require_trimmed", True):
            if text != text.strip():
                violations.append(StyleViolation(
                    rule="whitespace",
                    message="Text has leading or trailing whitespace",
                    severity="low",
                ))
        
        max_spaces = ws_config.get("max_consecutive_spaces", 1)
        pattern = r" {" + str(max_spaces + 1) + r",}"
        if re.search(pattern, text):
            violations.append(StyleViolation(
                rule="whitespace",
                message=f"Text has more than {max_spaces} consecutive spaces",
                severity="low",
            ))
        
        if ws_config.get("reject_tabs", True) and "\t" in text:
            violations.append(StyleViolation(
                rule="whitespace",
                message="Text contains tab characters",
                severity="medium",
            ))
        
        if not ws_config.get("allow_line_breaks", False):
            if "\n" in text or "\r" in text:
                violations.append(StyleViolation(
                    rule="whitespace",
                    message="Text contains line breaks",
                    severity="medium",
                ))
        
        return violations
    
    def _check_length(self, text: str) -> list[StyleViolation]:
        """Check length constraints."""
        violations = []
        length_config = self.config.get("length", {})
        
        words = text.split()
        word_count = len(words)
        char_count = len(text)
        
        min_words = length_config.get("min_words", 1)
        max_words = length_config.get("max_words", 1000)
        min_chars = length_config.get("min_chars", 1)
        max_chars = length_config.get("max_chars", 10000)
        
        if word_count < min_words:
            violations.append(StyleViolation(
                rule="length_violation",
                message=f"Text has {word_count} words, minimum is {min_words}",
                severity="high",
            ))
        
        if word_count > max_words:
            violations.append(StyleViolation(
                rule="length_violation",
                message=f"Text has {word_count} words, maximum is {max_words}",
                severity="high",
            ))
        
        if char_count < min_chars:
            violations.append(StyleViolation(
                rule="length_violation",
                message=f"Text has {char_count} characters, minimum is {min_chars}",
                severity="high",
            ))
        
        if char_count > max_chars:
            violations.append(StyleViolation(
                rule="length_violation",
                message=f"Text has {char_count} characters, maximum is {max_chars}",
                severity="high",
            ))
        
        max_word_len = length_config.get("max_word_length", 45)
        for word in words:
            if len(word) > max_word_len:
                violations.append(StyleViolation(
                    rule="length_violation",
                    message=f"Word '{word[:20]}...' exceeds max length {max_word_len}",
                    severity="medium",
                ))
                break
        
        return violations
    
    def _check_characters(self, text: str) -> list[StyleViolation]:
        """Check character set rules."""
        violations = []
        char_config = self.config.get("characters", {})
        
        forbidden = char_config.get("forbidden_chars", [])
        for char in forbidden:
            if char in text:
                violations.append(StyleViolation(
                    rule="forbidden_chars",
                    message=f"Text contains forbidden character: '{char}'",
                    severity="high",
                ))
        
        if char_config.get("reject_emojis", True):
            emoji_pattern = re.compile(
                "["
                "\U0001F600-\U0001F64F"
                "\U0001F300-\U0001F5FF"
                "\U0001F680-\U0001F6FF"
                "\U0001F1E0-\U0001F1FF"
                "\U00002702-\U000027B0"
                "\U000024C2-\U0001F251"
                "]+",
                flags=re.UNICODE,
            )
            if emoji_pattern.search(text):
                violations.append(StyleViolation(
                    rule="forbidden_chars",
                    message="Text contains emoji characters",
                    severity="high",
                ))
        
        if char_config.get("reject_control_chars", True):
            control_pattern = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
            if control_pattern.search(text):
                violations.append(StyleViolation(
                    rule="forbidden_chars",
                    message="Text contains control characters",
                    severity="critical",
                ))
        
        return violations
    
    def _check_forbidden_patterns(self, text: str) -> list[StyleViolation]:
        """Check for forbidden patterns."""
        violations = []
        
        for item in self._forbidden_patterns:
            match = item["pattern"].search(text)
            if match:
                violations.append(StyleViolation(
                    rule="forbidden_pattern",
                    message=item["message"],
                    span=(match.start(), match.end()),
                    severity="high",
                ))
        
        return violations
    
    def _check_punctuation(self, text: str) -> list[StyleViolation]:
        """Check punctuation rules."""
        violations = []
        punct_config = self.config.get("punctuation", {})
        
        if punct_config.get("require_sentence_ending", True):
            allowed = punct_config.get("allowed_sentence_endings", [".", "?", "!"])
            text_stripped = text.strip()
            if text_stripped and text_stripped[-1] not in allowed:
                violations.append(StyleViolation(
                    rule="style_punctuation",
                    message="Text does not end with sentence-ending punctuation",
                    severity="medium",
                ))
        
        if punct_config.get("require_balanced_quotes", True):
            for quote in punct_config.get("quote_styles", ['"', "'"]):
                if text.count(quote) % 2 != 0:
                    violations.append(StyleViolation(
                        rule="style_punctuation",
                        message=f"Unbalanced {quote} quotes",
                        severity="medium",
                    ))
        
        return violations
    
    def _check_casing(self, text: str) -> list[StyleViolation]:
        """Check casing rules."""
        violations = []
        case_config = self.config.get("casing", {})
        
        if case_config.get("require_sentence_start_capital", True):
            text_stripped = text.strip()
            if text_stripped and text_stripped[0].isalpha() and not text_stripped[0].isupper():
                violations.append(StyleViolation(
                    rule="style_casing",
                    message="Sentence does not start with capital letter",
                    severity="medium",
                ))
        
        max_caps = case_config.get("max_all_caps_words", 3)
        exceptions = set(case_config.get("all_caps_exceptions", []))
        words = text.split()
        caps_words = [w for w in words if w.isupper() and len(w) > 1 and w not in exceptions]
        if len(caps_words) > max_caps:
            violations.append(StyleViolation(
                rule="style_casing",
                message=f"Too many ALL CAPS words ({len(caps_words)} > {max_caps})",
                severity="medium",
            ))
        
        return violations
    
    def _check_repetition(self, text: str) -> list[StyleViolation]:
        """Check repetition rules."""
        violations = []
        rep_config = self.config.get("repetition", {})
        
        max_word_rep = rep_config.get("max_word_repetition", 2)
        exceptions = set(rep_config.get("repetition_exceptions", []))
        words = text.lower().split()
        
        streak = 1
        for i in range(1, len(words)):
            if words[i] == words[i-1] and words[i] not in exceptions:
                streak += 1
                if streak > max_word_rep:
                    violations.append(StyleViolation(
                        rule="repetition",
                        message=f"Word '{words[i]}' repeated {streak} times consecutively",
                        severity="medium",
                    ))
                    break
            else:
                streak = 1
        
        max_char_rep = rep_config.get("max_char_repetition", 3)
        pattern = r"(.)\1{" + str(max_char_rep) + r",}"
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            char = match.group(1)
            if char.isalpha():
                violations.append(StyleViolation(
                    rule="repetition",
                    message=f"Character '{char}' repeated excessively",
                    severity="medium",
                ))
        
        return violations
    
    def _compute_quality_score(
        self,
        text: str,
        violations: list[StyleViolation],
    ) -> float:
        """Compute overall text quality score (0-1)."""
        if not text.strip():
            return 0.0
        
        score = 1.0
        
        severity_penalties = {
            "critical": 0.5,
            "high": 0.2,
            "medium": 0.1,
            "low": 0.05,
        }
        
        for v in violations:
            score -= severity_penalties.get(v.severity, 0.1)
        
        return max(0.0, score)
    
    def _normalize_text(self, text: str) -> str:
        """Basic normalization for storage."""
        text = text.strip()
        text = re.sub(r"\s+", " ", text)
        return text
