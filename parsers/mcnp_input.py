"""
MCNP Input Deck Parser

Parses MCNP input decks into Cell, Surface, and Data blocks.
Validates geometry by cross-referencing surface IDs.
"""

import re
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class ErrorSeverity(Enum):
    """Severity levels for validation errors."""
    CRITICAL = "critical"  # Will cause MCNP to fail
    WARNING = "warning"    # May cause issues
    INFO = "info"          # Informational


@dataclass
class ParsedDeck:
    """Container for parsed MCNP input deck sections."""
    cells: List[str]
    surfaces: List[str]
    data: List[str]
    raw_cells: str
    raw_surfaces: str
    raw_data: str
    title: str = ""


@dataclass
class ValidationError:
    """Represents a validation error or warning."""
    error_type: str
    message: str
    severity: ErrorSeverity = ErrorSeverity.CRITICAL
    line_number: Optional[int] = None
    cell_id: Optional[int] = None
    surface_id: Optional[int] = None
    material_id: Optional[int] = None


def parse_input_deck(text: str) -> Tuple[ParsedDeck, List[ValidationError]]:
    """
    Parse MCNP input deck into Cell, Surface, and Data blocks.
    
    MCNP input format:
    - Title card (first line)
    - Cell cards
    - Blank line delimiter
    - Surface cards
    - Blank line delimiter
    - Data cards
    
    Args:
        text: Raw MCNP input deck text
        
    Returns:
        Tuple of (ParsedDeck, list of format errors)
    """
    errors = []
    lines = text.strip().split('\n')
    
    if len(lines) < 2:
        return ParsedDeck([], [], [], "", "", "", ""), errors
    
    title = lines[0] if lines else ""
    content_lines = lines[1:]
    
    # Find blank line delimiters and check for consecutive blanks
    blank_indices = []
    prev_was_blank = False
    
    for i, line in enumerate(content_lines):
        is_blank = line.strip() == ''
        
        if is_blank:
            # Check for consecutive blank lines (MCNP format error)
            if prev_was_blank and blank_indices:
                errors.append(ValidationError(
                    error_type="Format Error",
                    message=f"Consecutive blank lines detected at lines {blank_indices[-1]+2} and {i+2}. "
                            "In MCNP, consecutive blank lines terminate input prematurely.",
                    severity=ErrorSeverity.CRITICAL,
                    line_number=i + 2  # +1 for title, +1 for 1-indexing
                ))
            blank_indices.append(i)
        
        prev_was_blank = is_blank
    
    # Filter to only keep the first blank in each consecutive group
    filtered_indices = []
    for i, idx in enumerate(blank_indices):
        if i == 0 or idx > blank_indices[i-1] + 1:
            filtered_indices.append(idx)
    
    blank_indices = filtered_indices
    
    # Parse based on blank line positions
    if len(blank_indices) == 0:
        cells_raw = '\n'.join(content_lines)
        errors.append(ValidationError(
            error_type="Format Warning",
            message="No blank line delimiters found. Treating entire input as cell cards.",
            severity=ErrorSeverity.WARNING
        ))
        return ParsedDeck(
            cells=_extract_cards(cells_raw),
            surfaces=[],
            data=[],
            raw_cells=cells_raw,
            raw_surfaces="",
            raw_data="",
            title=title
        ), errors
    elif len(blank_indices) == 1:
        cells_raw = '\n'.join(content_lines[:blank_indices[0]])
        surfaces_raw = '\n'.join(content_lines[blank_indices[0]+1:])
        errors.append(ValidationError(
            error_type="Format Warning", 
            message="Only one blank line delimiter found. No data cards section detected.",
            severity=ErrorSeverity.WARNING
        ))
        return ParsedDeck(
            cells=_extract_cards(cells_raw),
            surfaces=_extract_cards(surfaces_raw),
            data=[],
            raw_cells=cells_raw,
            raw_surfaces=surfaces_raw,
            raw_data="",
            title=title
        ), errors
    else:
        cells_raw = '\n'.join(content_lines[:blank_indices[0]])
        surfaces_raw = '\n'.join(content_lines[blank_indices[0]+1:blank_indices[1]])
        data_raw = '\n'.join(content_lines[blank_indices[1]+1:])
        
        # Check for empty blocks
        if not cells_raw.strip():
            errors.append(ValidationError(
                error_type="Format Warning",
                message="Cell cards section is empty.",
                severity=ErrorSeverity.WARNING
            ))
        if not surfaces_raw.strip():
            errors.append(ValidationError(
                error_type="Format Warning",
                message="Surface cards section is empty.",
                severity=ErrorSeverity.WARNING
            ))
        
        return ParsedDeck(
            cells=_extract_cards(cells_raw),
            surfaces=_extract_cards(surfaces_raw),
            data=_extract_cards(data_raw),
            raw_cells=cells_raw,
            raw_surfaces=surfaces_raw,
            raw_data=data_raw,
            title=title
        ), errors


def _extract_cards(block: str) -> List[str]:
    """
    Extract individual cards from a block, handling continuation lines.
    
    Continuation lines in MCNP start with 5+ spaces.
    """
    if not block.strip():
        return []
    
    cards = []
    current_card = []
    
    for line in block.split('\n'):
        # Skip comment lines (start with c or C)
        if line.strip().lower().startswith('c ') or line.strip().lower() == 'c':
            continue
        
        # Check if continuation line (starts with 5+ spaces)
        if line.startswith('     ') and current_card:
            current_card.append(line.strip())
        else:
            # Save previous card if exists
            if current_card:
                cards.append(' '.join(current_card))
            current_card = [line.strip()] if line.strip() else []
    
    # Don't forget the last card
    if current_card:
        cards.append(' '.join(current_card))
    
    return cards


def extract_surface_refs(cell_cards: List[str]) -> Dict[int, Set[int]]:
    """
    Extract surface IDs referenced in cell cards.
    
    Returns dict mapping cell ID to set of referenced surface IDs.
    """
    cell_surfaces = {}
    
    for card in cell_cards:
        if not card.strip():
            continue
            
        parts = card.split()
        if len(parts) < 2:
            continue
            
        try:
            cell_id = int(parts[0])
        except ValueError:
            continue
        
        surfaces = set()
        exclude_patterns = {'imp', 'vol', 'tmp', 'trcl', 'fill', 'lat', 'u', 'like', 'but'}
        
        in_keyword = False
        for i, part in enumerate(parts[1:], 1):
            if in_keyword:
                in_keyword = False
                continue
            
            lower_part = part.lower().split('=')[0].split(':')[0]
            if lower_part in exclude_patterns:
                in_keyword = '=' not in part
                continue
            
            clean_part = re.sub(r'[():#]', ' ', part)
            for token in clean_part.split():
                try:
                    surf_id = int(token)
                    surfaces.add(abs(surf_id))
                except ValueError:
                    pass
        
        cell_surfaces[cell_id] = surfaces
    
    return cell_surfaces


def extract_surface_defs(surface_cards: List[str]) -> Tuple[Set[int], List[int]]:
    """
    Extract defined surface IDs from surface cards.
    
    Returns tuple of (set of defined surface IDs, list of duplicates).
    """
    defined_surfaces = set()
    duplicates = []
    
    for card in surface_cards:
        if not card.strip():
            continue
        
        parts = card.split()
        if not parts:
            continue
        
        try:
            first_part = parts[0]
            if first_part.startswith('*'):
                first_part = first_part[1:]
            surf_id = int(first_part)
            
            if surf_id in defined_surfaces:
                duplicates.append(surf_id)
            else:
                defined_surfaces.add(surf_id)
        except ValueError:
            pass
    
    return defined_surfaces, duplicates


def extract_cell_ids(cell_cards: List[str]) -> Tuple[Set[int], List[int]]:
    """
    Extract cell IDs and detect duplicates.
    
    Returns tuple of (set of cell IDs, list of duplicates).
    """
    cell_ids = set()
    duplicates = []
    
    for card in cell_cards:
        if not card.strip():
            continue
        
        parts = card.split()
        if not parts:
            continue
        
        try:
            cell_id = int(parts[0])
            if cell_id in cell_ids:
                duplicates.append(cell_id)
            else:
                cell_ids.add(cell_id)
        except ValueError:
            pass
    
    return cell_ids, duplicates


def extract_material_refs(cell_cards: List[str]) -> Dict[int, int]:
    """
    Extract material IDs referenced in cell cards.
    
    Returns dict mapping cell ID to material ID.
    """
    cell_materials = {}
    
    for card in cell_cards:
        if not card.strip():
            continue
        
        parts = card.split()
        if len(parts) < 2:
            continue
        
        try:
            cell_id = int(parts[0])
            mat_id = int(parts[1])
            cell_materials[cell_id] = mat_id
        except ValueError:
            pass
    
    return cell_materials


def extract_material_defs(data_cards: List[str]) -> Set[int]:
    """
    Extract defined material IDs from data cards.
    
    Material cards start with 'm' or 'M' followed by a number.
    """
    defined_materials = set()
    
    for card in data_cards:
        if not card.strip():
            continue
        
        # Check for material card: m1, m2, M10, etc.
        match = re.match(r'^[mM](\d+)', card.strip())
        if match:
            mat_id = int(match.group(1))
            defined_materials.add(mat_id)
    
    return defined_materials


def validate_geometry(text: str) -> Tuple[ParsedDeck, List[ValidationError]]:
    """
    Parse input deck and perform comprehensive validation.
    
    Checks:
    - Format errors (consecutive blank lines, empty blocks)
    - Undefined surface references
    - Undefined material references
    - Duplicate surface/cell IDs
    
    Returns:
        Tuple of (ParsedDeck, list of ValidationErrors)
    """
    deck, errors = parse_input_deck(text)
    
    if not deck.cells and not deck.surfaces:
        return deck, errors
    
    # Check for duplicate cell IDs
    _, duplicate_cells = extract_cell_ids(deck.cells)
    for cell_id in duplicate_cells:
        errors.append(ValidationError(
            error_type="Duplicate Cell",
            message=f"Cell ID {cell_id} is defined multiple times.",
            severity=ErrorSeverity.CRITICAL,
            cell_id=cell_id
        ))
    
    # Check for duplicate surface IDs
    defined_surfaces, duplicate_surfaces = extract_surface_defs(deck.surfaces)
    for surf_id in duplicate_surfaces:
        errors.append(ValidationError(
            error_type="Duplicate Surface",
            message=f"Surface ID {surf_id} is defined multiple times.",
            severity=ErrorSeverity.CRITICAL,
            surface_id=surf_id
        ))
    
    # Check surface references
    cell_surfaces = extract_surface_refs(deck.cells)
    for cell_id, referenced in cell_surfaces.items():
        missing = referenced - defined_surfaces
        for surf_id in sorted(missing):
            if surf_id == 0:
                continue
            errors.append(ValidationError(
                error_type="Geometry Error",
                message=f"Cell {cell_id} references undefined Surface {surf_id}.",
                severity=ErrorSeverity.CRITICAL,
                cell_id=cell_id,
                surface_id=surf_id
            ))
    
    # Check material references
    cell_materials = extract_material_refs(deck.cells)
    defined_materials = extract_material_defs(deck.data)
    
    for cell_id, mat_id in cell_materials.items():
        if mat_id == 0:  # Void cell
            continue
        if mat_id not in defined_materials:
            errors.append(ValidationError(
                error_type="Material Error",
                message=f"Cell {cell_id} references undefined Material {mat_id}.",
                severity=ErrorSeverity.CRITICAL,
                cell_id=cell_id,
                material_id=mat_id
            ))
    
    return deck, errors
