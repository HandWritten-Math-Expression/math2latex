"""
LaTeX label normalization for CROHME.

Canonicalizes LaTeX expressions to reduce spurious ambiguity:
- Normalize whitespace
- Standardize brace usage
- Normalize fraction forms
- Order sub/superscripts consistently

IMPORTANT: Document any difference from BTTR/CoMER preprocessing
so ExpRate stays comparable. If our normalizer is more aggressive,
our ExpRate is inflated relative to theirs.
"""

import re
from typing import List


def normalize_latex(latex: str) -> str:
    """Normalize a LaTeX expression to canonical form.
    
    Applied to both ground-truth labels (during vocab building / training)
    and predictions (during evaluation). Must be idempotent:
    normalize(normalize(s)) == normalize(s).
    
    Args:
        latex: Raw LaTeX string.
        
    Returns:
        Normalized LaTeX string.
    """
    s = latex.strip()
    
    # Remove leading/trailing $ or \( \) wrappers if present
    s = s.strip("$")
    s = s.strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    
    # --- Whitespace normalization ---
    # Collapse multiple spaces into one
    s = re.sub(r"\s+", " ", s)
    
    # Remove spaces around braces (but not inside command names)
    s = re.sub(r"\s*\{\s*", "{", s)
    s = re.sub(r"\s*\}\s*", "}", s)
    
    # Remove spaces around ^ and _
    s = re.sub(r"\s*\^\s*", "^", s)
    s = re.sub(r"\s*_\s*", "_", s)

    # Merge adjacent digits separated by spaces: '2 5' -> '25'
    while re.search(r"(\d)\s+(\d)", s):
        s = re.sub(r"(\d)\s+(\d)", r"\1\2", s)
    
    # --- Brace normalization ---
    # Add braces around single-char sub/superscripts for consistency:
    # x^2 → x^{2}, x_i → x_{i}
    # But don't wrap if already braced: x^{2} stays x^{2}
    # And don't wrap commands: x^\alpha stays x^\alpha (will be wrapped below)
    s = _normalize_single_char_scripts(s)
    
    # --- Fraction normalization ---
    # \dfrac → \frac, \tfrac → \frac
    s = s.replace("\\dfrac", "\\frac")
    s = s.replace("\\tfrac", "\\frac")
    
    # --- Command normalization ---
    # \left( → \left( (already canonical)
    # \right) → \right) (already canonical)
    # \mathbf → \boldsymbol is NOT normalized (these are genuinely different)
    
    # --- Remove redundant braces around entire expression or standalone terms ---
    # {a+b} → a+b if the braces wrap the whole expression
    s = _strip_outer_braces(s)
    # {x^{2}} + y → x^{2} + y (redundant term wrapper braces)
    s = re.sub(r"(^|[\+\-\=\(\[\s])\s*\{([a-zA-Z0-9\^_\{\}\s]+?)\}", r"\1\2", s)
    
    # --- Delimiter balancing (fixes orphan \right, unclosed \left, unbalanced parens) ---
    s = _balance_delimiters(s)
    
    # Final whitespace cleanup
    s = s.strip()
    
    return s


def _balance_delimiters(s: str) -> str:
    """Balances \left and \right and parentheses to prevent KaTeX parse errors."""
    # Normalize spaces after \left and \right
    s = re.sub(r"\\left\s*([(\[{\|.])", r"\\left\1", s)
    s = re.sub(r"\\right\s*([)\]\}\|.])", r"\\right\1", s)
    
    tokens = re.split(r"(\\left[([{\\.|]|\\right[)\]\}\\|.]|\\left|\\right)", s)
    stack = []
    out = []
    for t in tokens:
        if not t:
            continue
        if t.startswith(r"\left"):
            stack.append(t)
            out.append(t)
        elif t.startswith(r"\right"):
            if stack:
                stack.pop()
                out.append(t)
            else:
                # Stray \right without matching \left
                delim = t.replace(r"\right", "")
                if delim in [")", "]", "}", "|"]:
                    out.append(delim)
        else:
            out.append(t)
            
    while stack:
        stack.pop()
        out.append(r"\right.")
        
    res = "".join(out)
    
    # Balance parentheses
    open_p = res.count("(")
    close_p = res.count(")")
    if close_p > open_p:
        diff = close_p - open_p
        for _ in range(diff):
            res = re.sub(r"\)\s*$", "", res)
    elif open_p > close_p:
        res += ")" * (open_p - close_p)
        
    return res


def _normalize_single_char_scripts(s: str) -> str:
    """Add braces around single-character sub/superscripts.
    
    x^2 → x^{2}
    x_i → x_{i}
    x^{2} → x^{2} (unchanged)
    x^\alpha → x^{\alpha} (wraps the command)
    """
    result = []
    i = 0
    while i < len(s):
        if s[i] in ("^", "_") and i + 1 < len(s):
            result.append(s[i])
            i += 1
            
            if s[i] == "{":
                # Already braced, skip
                result.append(s[i])
                i += 1
            elif s[i] == "\\":
                # LaTeX command — find the end and wrap in braces
                cmd_start = i
                i += 1
                while i < len(s) and s[i].isalpha():
                    i += 1
                cmd = s[cmd_start:i]
                result.append("{")
                result.append(cmd)
                result.append("}")
            else:
                # Single character — wrap in braces
                result.append("{")
                result.append(s[i])
                result.append("}")
                i += 1
        else:
            result.append(s[i])
            i += 1
    
    return "".join(result)


def _strip_outer_braces(s: str) -> str:
    """Remove braces that wrap the entire expression, if balanced.
    
    {a+b} → a+b
    {a}+{b} → {a}+{b} (not stripped, braces don't wrap the whole thing)
    """
    if not (s.startswith("{") and s.endswith("}")):
        return s
    
    # Check if the opening brace matches the closing one
    depth = 0
    for i, c in enumerate(s):
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and i < len(s) - 1:
                # The opening brace closes before the end
                return s
    
    # The opening brace matches the final closing brace — strip them
    return s[1:-1]


def tokenize_latex(latex: str) -> List[str]:
    """Tokenize a (normalized) LaTeX string into a list of tokens.
    
    Splits into meaningful LaTeX tokens:
    - Commands: \\frac, \\alpha, \\sqrt, etc.
    - Single characters: a, b, x, 1, 2, +, -, etc.
    - Braces and brackets: {, }, [, ], (, )
    - Operators: ^, _, &
    - Special: \\\\, \\left, \\right
    
    Args:
        latex: Normalized LaTeX string.
        
    Returns:
        List of token strings.
    """
    tokens = []
    i = 0
    
    while i < len(latex):
        c = latex[i]
        
        if c == " ":
            # Skip whitespace (already normalized)
            i += 1
            
        elif c == "\\":
            # LaTeX command or escaped character
            if i + 1 < len(latex) and not latex[i + 1].isalpha():
                # Escaped character: \\, \{, \}, \,, etc.
                tokens.append(latex[i:i + 2])
                i += 2
            else:
                # Command: \frac, \alpha, etc.
                j = i + 1
                while j < len(latex) and latex[j].isalpha():
                    j += 1
                tokens.append(latex[i:j])
                i = j
                
        elif c in "{}[]()^_&=<>!|.,;:'+/-*":
            tokens.append(c)
            i += 1
            
        elif c.isalnum():
            # Single alphanumeric character
            tokens.append(c)
            i += 1
            
        else:
            # Any other character
            tokens.append(c)
            i += 1
    
    return tokens
