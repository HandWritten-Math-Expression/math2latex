"""
InkML parser for CROHME dataset.

Parses .inkml files into stroke data (list of (x, y) coordinate sequences)
and LaTeX labels. Handles CROHME 2013, 2014, 2016, and 2019 formats.

InkML structure:
    <ink xmlns="http://www.w3.org/2003/InkML">
      <annotation type="truth">x^{2}+y</annotation>
      <trace id="0">x1 y1, x2 y2, x3 y3, ...</trace>
      <trace id="1">x4 y4, x5 y5, ...</trace>
    </ink>
"""

import os
import glob
import logging
from typing import List, Tuple, Optional, Dict
from xml.etree import ElementTree as ET

import numpy as np

logger = logging.getLogger(__name__)

# InkML namespace
INKML_NS = {"ink": "http://www.w3.org/2003/InkML"}


def parse_trace(trace_text: str) -> np.ndarray:
    """Parse a single <trace> element's text into an array of (x, y) points.
    
    InkML traces store coordinates as "x1 y1, x2 y2, ..." or
    "x1 y1 t1, x2 y2 t2, ..." (with optional timestamp). We ignore
    everything after the first two values per point.
    
    Args:
        trace_text: Raw text content of a <trace> element.
        
    Returns:
        np.ndarray of shape (N, 2), dtype float32.
    """
    points = []
    # Split by comma to get individual points
    for point_str in trace_text.strip().split(","):
        parts = point_str.strip().split()
        if len(parts) >= 2:
            try:
                x, y = float(parts[0]), float(parts[1])
                points.append((x, y))
            except ValueError:
                continue
    
    if not points:
        return np.empty((0, 2), dtype=np.float32)
    
    return np.array(points, dtype=np.float32)


def parse_inkml(filepath: str) -> Optional[Dict]:
    """Parse a single .inkml file.
    
    Args:
        filepath: Path to the .inkml file.
        
    Returns:
        Dict with keys:
            'strokes': List[np.ndarray], each of shape (N_i, 2)
            'label': str, the LaTeX label
            'filename': str, basename without extension
        Returns None if the file cannot be parsed or has no strokes/label.
    """
    try:
        tree = ET.parse(filepath)
    except ET.ParseError:
        logger.warning(f"Failed to parse XML: {filepath}")
        return None
    
    root = tree.getroot()
    
    # Handle namespace — some files use it, some don't
    # Try with namespace first, then without
    label = None
    for ns_prefix in [INKML_NS, {}]:
        ns = ns_prefix.get("ink", "")
        prefix = f"{{{ns}}}" if ns else ""
        
        # Extract label from <annotation type="truth">
        for annotation in root.iter(f"{prefix}annotation"):
            ann_type = annotation.get("type", "")
            if ann_type in ("truth", "writer"):
                if ann_type == "truth" and annotation.text:
                    label = annotation.text.strip()
                    break
        
        if label is not None:
            break
    
    # Also try without namespace prefix as fallback
    if label is None:
        for annotation in root.iter("annotation"):
            ann_type = annotation.get("type", "")
            if ann_type == "truth" and annotation.text:
                label = annotation.text.strip()
                break
    
    if label is None:
        logger.warning(f"No label found: {filepath}")
        return None
    
    # Remove leading/trailing $ signs that some CROHME files include
    label = label.strip("$ ")
    
    if not label:
        logger.warning(f"Empty label: {filepath}")
        return None
    
    # Extract strokes from <trace> elements
    strokes = []
    for ns_prefix in [INKML_NS, {}]:
        ns = ns_prefix.get("ink", "")
        prefix = f"{{{ns}}}" if ns else ""
        
        for trace in root.iter(f"{prefix}trace"):
            if trace.text:
                points = parse_trace(trace.text)
                if len(points) > 0:
                    strokes.append(points)
        
        if strokes:
            break
    
    # Fallback: try without namespace
    if not strokes:
        for trace in root.iter("trace"):
            if trace.text:
                points = parse_trace(trace.text)
                if len(points) > 0:
                    strokes.append(points)
    
    if not strokes:
        logger.warning(f"No strokes found: {filepath}")
        return None
    
    filename = os.path.splitext(os.path.basename(filepath))[0]
    
    return {
        "strokes": strokes,
        "label": label,
        "filename": filename,
    }


def parse_directory(
    directory: str,
    extensions: Tuple[str, ...] = (".inkml", ".InkML"),
) -> List[Dict]:
    """Parse all InkML files in a directory (recursively).
    
    Args:
        directory: Path to directory containing .inkml files.
        extensions: File extensions to look for.
        
    Returns:
        List of parsed samples (dicts with 'strokes', 'label', 'filename').
    """
    samples = []
    files_found = 0
    
    for ext in extensions:
        pattern = os.path.join(directory, "**", f"*{ext}")
        for filepath in sorted(glob.glob(pattern, recursive=True)):
            files_found += 1
            result = parse_inkml(filepath)
            if result is not None:
                samples.append(result)
    
    logger.info(
        f"Parsed {len(samples)}/{files_found} files from {directory}"
    )
    return samples


def get_stroke_stats(samples: List[Dict]) -> Dict:
    """Compute statistics about the parsed strokes for debugging.
    
    Args:
        samples: List of parsed samples.
        
    Returns:
        Dict with stroke statistics.
    """
    n_strokes = [len(s["strokes"]) for s in samples]
    n_points = [sum(len(st) for st in s["strokes"]) for s in samples]
    label_lens = [len(s["label"]) for s in samples]
    
    return {
        "n_samples": len(samples),
        "strokes_per_sample": {
            "min": min(n_strokes) if n_strokes else 0,
            "max": max(n_strokes) if n_strokes else 0,
            "mean": np.mean(n_strokes) if n_strokes else 0,
        },
        "points_per_sample": {
            "min": min(n_points) if n_points else 0,
            "max": max(n_points) if n_points else 0,
            "mean": np.mean(n_points) if n_points else 0,
        },
        "label_length": {
            "min": min(label_lens) if label_lens else 0,
            "max": max(label_lens) if label_lens else 0,
            "mean": np.mean(label_lens) if label_lens else 0,
        },
    }
