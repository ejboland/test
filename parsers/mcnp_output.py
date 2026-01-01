"""
MCNP Output File Parser

Parses MCNP output files to extract tally data,
specifically F4 flux tallies from Table 100 blocks.
"""

import re
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TallyInfo:
    """Container for tally metadata."""
    tally_number: int
    tally_type: str
    particle: str
    cells: List[int]


def find_tally_blocks(text: str) -> List[Tuple[int, int, int]]:
    """
    Find F4 tally blocks in MCNP output.
    
    Returns list of tuples: (tally_number, start_pos, end_pos)
    """
    blocks = []
    
    # Pattern for tally header: "1tally" followed by tally number
    pattern = r'1tally\s+(\d+)'
    
    matches = list(re.finditer(pattern, text))
    
    for i, match in enumerate(matches):
        tally_num = int(match.group(1))
        start = match.start()
        
        # End is either next tally block or end of file
        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)
        
        blocks.append((tally_num, start, end))
    
    return blocks


def parse_f4_tally(text: str, tally_number: Optional[int] = None) -> pd.DataFrame:
    """
    Parse F4 flux tally data from MCNP output.
    
    Extracts energy bins, flux values, and relative errors.
    
    Args:
        text: MCNP output file content
        tally_number: Specific tally to parse (None = first F4 tally)
        
    Returns:
        DataFrame with columns: energy, flux, rel_error
    """
    # Find tally blocks
    blocks = find_tally_blocks(text)
    
    if not blocks:
        # Try alternative format: look for "energy" header directly
        return _parse_energy_table(text)
    
    # Select appropriate block
    if tally_number is not None:
        block_text = None
        for num, start, end in blocks:
            if num == tally_number:
                block_text = text[start:end]
                break
        if block_text is None:
            return pd.DataFrame(columns=['energy', 'flux', 'rel_error'])
    else:
        # Use first block
        _, start, end = blocks[0]
        block_text = text[start:end]
    
    return _parse_energy_table(block_text)


def _parse_energy_table(text: str) -> pd.DataFrame:
    """
    Parse the energy/flux/error table from a tally block.
    """
    energies = []
    fluxes = []
    errors = []
    
    # Look for the data section - typically after "energy" header
    # Pattern: energy     flux       rel_error
    lines = text.split('\n')
    
    in_data_section = False
    
    for line in lines:
        line = line.strip()
        
        # Detect start of data section
        if 'energy' in line.lower() and not in_data_section:
            in_data_section = True
            continue
        
        if not in_data_section:
            continue
        
        # Skip empty lines and total line
        if not line or 'total' in line.lower():
            continue
        
        # Try to parse data line
        parts = line.split()
        
        # Valid data line should have at least 2 numbers (energy, value)
        if len(parts) >= 2:
            try:
                energy = float(parts[0])
                flux = float(parts[1])
                error = float(parts[2]) if len(parts) >= 3 else 0.0
                
                energies.append(energy)
                fluxes.append(flux)
                errors.append(error)
            except ValueError:
                # Not a data line, might be end of section
                if energies:  # We have some data, probably end of table
                    break
    
    return pd.DataFrame({
        'energy': energies,
        'flux': fluxes,
        'rel_error': errors
    })


def calculate_lethargy_flux(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate flux per unit lethargy.
    
    Lethargy u = ln(E_ref / E), where E_ref is typically 10 MeV
    Flux per lethargy = flux / Δu
    
    For energy bins, Δu = ln(E_high / E_low)
    
    Args:
        df: DataFrame with 'energy' and 'flux' columns
        
    Returns:
        DataFrame with added 'lethargy' and 'flux_per_lethargy' columns
    """
    if df.empty or len(df) < 2:
        df = df.copy()
        df['lethargy'] = []
        df['flux_per_lethargy'] = []
        df['energy_mid'] = []
        return df
    
    df = df.copy()
    
    # Energy bins - use midpoint for plotting
    energies = df['energy'].values
    
    # Calculate midpoint energies and lethargy widths
    energy_mids = []
    lethargy_widths = []
    
    # Assume energy values are upper bin boundaries
    # First bin starts from a small energy (thermal ~ 1e-11 MeV)
    e_low = 1e-11
    
    for e_high in energies:
        if e_high <= 0:
            e_high = 1e-11
        e_mid = np.sqrt(e_low * e_high)  # Geometric mean
        delta_u = np.log(e_high / e_low) if e_high > e_low else 1e-10
        
        energy_mids.append(e_mid)
        lethargy_widths.append(delta_u)
        
        e_low = e_high
    
    df['energy_mid'] = energy_mids
    df['lethargy'] = lethargy_widths
    
    # Flux per unit lethargy
    df['flux_per_lethargy'] = df['flux'] / df['lethargy']
    
    # Replace infinities and NaNs
    df['flux_per_lethargy'] = df['flux_per_lethargy'].replace([np.inf, -np.inf], np.nan)
    df['flux_per_lethargy'] = df['flux_per_lethargy'].fillna(0)
    
    return df


def get_available_tallies(text: str) -> List[int]:
    """
    Get list of available tally numbers in output file.
    """
    blocks = find_tally_blocks(text)
    return [num for num, _, _ in blocks]
