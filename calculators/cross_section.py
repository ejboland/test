"""
Macroscopic Cross-Section Calculator

Calculates atom densities and macroscopic cross-sections
for nuclear material mixtures.
"""

import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

# Avogadro's number
AVOGADRO = 6.02214076e23

# Conversion factor: 1 barn = 1e-24 cm²
BARN_TO_CM2 = 1e-24

# Expanded microscopic cross-section library (thermal total cross-sections in barns)
# These are approximate values for testing purposes
SIGMA_LIBRARY: Dict[str, float] = {
    # Light elements
    "1001": 20.4,      # H-1: hydrogen
    "1002": 3.4,       # H-2: deuterium
    "2004": 0.8,       # He-4: helium
    "5010": 3840.0,    # B-10: boron-10 (high absorber)
    "5011": 5.1,       # B-11: boron-11
    "6012": 4.7,       # C-12: carbon
    "7014": 11.5,      # N-14: nitrogen
    "8016": 3.8,       # O-16: oxygen
    # Structural materials
    "13027": 1.5,      # Al-27: aluminum
    "24052": 3.1,      # Cr-52: chromium
    "26056": 11.6,     # Fe-56: iron
    "28058": 17.8,     # Ni-58: nickel
    "40090": 6.4,      # Zr-90: zirconium
    # Fissile/fertile
    "92234": 116.0,    # U-234
    "92235": 585.0,    # U-235: uranium-235 (fissile)
    "92238": 11.8,     # U-238: uranium-238 (fertile)
    "94239": 747.0,    # Pu-239: plutonium-239 (fissile)
    "94240": 289.0,    # Pu-240
    "94241": 1012.0,   # Pu-241 (fissile)
}

# Isotope names for display
ISOTOPE_NAMES: Dict[str, str] = {
    "1001": "H-1",
    "1002": "H-2",
    "2004": "He-4",
    "5010": "B-10",
    "5011": "B-11",
    "6012": "C-12",
    "7014": "N-14",
    "8016": "O-16",
    "13027": "Al-27",
    "24052": "Cr-52",
    "26056": "Fe-56",
    "28058": "Ni-58",
    "40090": "Zr-90",
    "92234": "U-234",
    "92235": "U-235",
    "92238": "U-238",
    "94239": "Pu-239",
    "94240": "Pu-240",
    "94241": "Pu-241",
}

# Standard atomic weights (g/mol)
ATOMIC_WEIGHTS: Dict[str, float] = {
    "1001": 1.00784,
    "1002": 2.01410,
    "2004": 4.00260,
    "5010": 10.01294,
    "5011": 11.00931,
    "6012": 12.00000,
    "7014": 14.00307,
    "8016": 15.99491,
    "13027": 26.98154,
    "24052": 51.94051,
    "26056": 55.93494,
    "28058": 57.93535,
    "40090": 89.90470,
    "92234": 234.04095,
    "92235": 235.04393,
    "92238": 238.05079,
    "94239": 239.05216,
    "94240": 240.05381,
    "94241": 241.05685,
}

# Common material presets
MATERIAL_PRESETS: Dict[str, Dict] = {
    "Water (H2O)": {
        "density": 1.0,
        "isotopes": [
            {"zaid": "1001.80c", "weight_fraction": 0.111894, "atomic_weight": 1.00784},
            {"zaid": "8016.80c", "weight_fraction": 0.888106, "atomic_weight": 15.99491},
        ]
    },
    "Heavy Water (D2O)": {
        "density": 1.107,
        "isotopes": [
            {"zaid": "1002.80c", "weight_fraction": 0.201133, "atomic_weight": 2.01410},
            {"zaid": "8016.80c", "weight_fraction": 0.798867, "atomic_weight": 15.99491},
        ]
    },
    "UO2 (3% enriched)": {
        "density": 10.5,
        "isotopes": [
            {"zaid": "92235.80c", "weight_fraction": 0.02644, "atomic_weight": 235.04393},
            {"zaid": "92238.80c", "weight_fraction": 0.85505, "atomic_weight": 238.05079},
            {"zaid": "8016.80c", "weight_fraction": 0.11851, "atomic_weight": 15.99491},
        ]
    },
    "Stainless Steel 304": {
        "density": 7.92,
        "isotopes": [
            {"zaid": "26056.80c", "weight_fraction": 0.695, "atomic_weight": 55.93494},
            {"zaid": "24052.80c", "weight_fraction": 0.190, "atomic_weight": 51.94051},
            {"zaid": "28058.80c", "weight_fraction": 0.095, "atomic_weight": 57.93535},
            {"zaid": "6012.80c", "weight_fraction": 0.020, "atomic_weight": 12.00000},
        ]
    },
    "Zircaloy-4": {
        "density": 6.55,
        "isotopes": [
            {"zaid": "40090.80c", "weight_fraction": 0.9823, "atomic_weight": 89.90470},
            {"zaid": "26056.80c", "weight_fraction": 0.0021, "atomic_weight": 55.93494},
            {"zaid": "24052.80c", "weight_fraction": 0.0010, "atomic_weight": 51.94051},
        ]
    },
    "Air (dry)": {
        "density": 0.001205,
        "isotopes": [
            {"zaid": "7014.80c", "weight_fraction": 0.755, "atomic_weight": 14.00307},
            {"zaid": "8016.80c", "weight_fraction": 0.232, "atomic_weight": 15.99491},
        ]
    },
    "Borated Water (2000 ppm)": {
        "density": 1.0,
        "isotopes": [
            {"zaid": "1001.80c", "weight_fraction": 0.1117, "atomic_weight": 1.00784},
            {"zaid": "8016.80c", "weight_fraction": 0.8863, "atomic_weight": 15.99491},
            {"zaid": "5010.80c", "weight_fraction": 0.0004, "atomic_weight": 10.01294},
            {"zaid": "5011.80c", "weight_fraction": 0.0016, "atomic_weight": 11.00931},
        ]
    },
    "Graphite": {
        "density": 1.7,
        "isotopes": [
            {"zaid": "6012.80c", "weight_fraction": 1.0, "atomic_weight": 12.00000},
        ]
    },
}


@dataclass
class Isotope:
    """Container for isotope data."""
    zaid: str
    z: int
    a: int
    library: str
    weight_fraction: float
    atomic_weight: float
    
    @property
    def za_key(self) -> str:
        """Return Z*1000 + A key for cross-section lookup."""
        return f"{self.z}{self.a:03d}" if self.a < 1000 else f"{self.z}{self.a}"


@dataclass 
class CalculationResult:
    """Container for calculation results."""
    isotope: Isotope
    atom_density: float  # atoms/b-cm
    number_density: float  # atoms/cm³
    micro_xs: float  # barns
    macro_xs: float  # cm⁻¹
    mean_free_path: float  # cm


def parse_zaid(zaid_str: str) -> Tuple[int, int, str]:
    """
    Parse ZAID string into components.
    
    ZAID format: ZZZAAA.nnX
    - ZZZ: Atomic number (1-3 digits)
    - AAA: Mass number (2-3 digits)
    - nn: Library identifier number
    - X: Library type (c=continuous, d=discrete, etc.)
    
    Examples:
        92235.80c -> (92, 235, "80c")
        1001.70c -> (1, 1, "70c")
        8016.80c -> (8, 16, "80c")
    
    Args:
        zaid_str: ZAID string
        
    Returns:
        Tuple of (Z, A, library_suffix)
    """
    zaid_str = zaid_str.strip()
    
    if '.' in zaid_str:
        za_part, library = zaid_str.split('.', 1)
    else:
        za_part = zaid_str
        library = "80c"
    
    za_part = za_part.strip()
    za_num = int(za_part)
    
    z = za_num // 1000
    a = za_num % 1000
    
    if a == 0:
        a = z * 2
    
    return z, a, library


def calculate_atom_density(
    weight_fraction: float,
    atomic_weight: float,
    bulk_density: float
) -> Tuple[float, float]:
    """
    Calculate atom density from weight fraction.
    
    N_i = (ρ × w_i × N_A) / A_i
    
    Where:
        N_i = number density (atoms/cm³)
        ρ = bulk density (g/cm³)
        w_i = weight fraction
        N_A = Avogadro's number
        A_i = atomic weight (g/mol)
    
    Args:
        weight_fraction: Mass fraction (0-1)
        atomic_weight: Atomic weight in g/mol
        bulk_density: Material density in g/cm³
        
    Returns:
        Tuple of (atom_density in atoms/b-cm, number_density in atoms/cm³)
    """
    if atomic_weight <= 0:
        return 0.0, 0.0
    
    number_density = (bulk_density * weight_fraction * AVOGADRO) / atomic_weight
    atom_density = number_density * 1e-24
    
    return atom_density, number_density


def get_microscopic_xs(z: int, a: int) -> float:
    """
    Get microscopic cross-section from library.
    
    Returns cross-section in barns, or 0 if not found.
    """
    key = f"{z}{a:03d}" if a < 1000 else f"{z}{a}"
    
    if key in SIGMA_LIBRARY:
        return SIGMA_LIBRARY[key]
    
    key_alt = f"{z}{a}"
    if key_alt in SIGMA_LIBRARY:
        return SIGMA_LIBRARY[key_alt]
    
    return 0.0


def calculate_mixture(
    isotopes: List[Isotope],
    bulk_density: float
) -> List[CalculationResult]:
    """
    Calculate atom densities and cross-sections for a mixture.
    
    Args:
        isotopes: List of Isotope objects with weight fractions
        bulk_density: Mixture density in g/cm³
        
    Returns:
        List of CalculationResult objects
    """
    results = []
    
    for iso in isotopes:
        atom_dens, num_dens = calculate_atom_density(
            iso.weight_fraction,
            iso.atomic_weight,
            bulk_density
        )
        
        micro_xs = get_microscopic_xs(iso.z, iso.a)
        macro_xs = atom_dens * micro_xs
        
        # Mean free path λ = 1/Σ (in cm)
        mean_free_path = 1.0 / macro_xs if macro_xs > 0 else float('inf')
        
        results.append(CalculationResult(
            isotope=iso,
            atom_density=atom_dens,
            number_density=num_dens,
            micro_xs=micro_xs,
            macro_xs=macro_xs,
            mean_free_path=mean_free_path
        ))
    
    return results


def generate_material_card(
    results: List[CalculationResult],
    mat_number: int,
    use_atom_fraction: bool = False
) -> str:
    """
    Generate formatted MCNP material card.
    
    Format (weight fractions, negative values):
        Mm density  zaid1 -wf1
                    zaid2 -wf2
                    ...
    
    Format (atom fractions, positive values):
        Mm density  zaid1 af1
                    zaid2 af2
                    ...
    
    Args:
        results: List of calculation results
        mat_number: Material number for the card
        use_atom_fraction: If True, use atom fractions; else weight fractions
        
    Returns:
        Formatted material card string
    """
    if not results:
        return f"m{mat_number}  $ Empty material"
    
    lines = []
    total_atom_dens = sum(r.atom_density for r in results)
    
    for i, result in enumerate(results):
        iso = result.isotope
        zaid = f"{iso.z}{iso.a:03d}.{iso.library}" if iso.a < 1000 else f"{iso.z}{iso.a}.{iso.library}"
        
        if use_atom_fraction:
            if total_atom_dens > 0:
                frac = result.atom_density / total_atom_dens
            else:
                frac = 0
            frac_str = f"{frac:.6e}"
        else:
            frac = -iso.weight_fraction
            frac_str = f"{frac:.6e}"
        
        za_key = f"{iso.z}{iso.a:03d}" if iso.a < 1000 else f"{iso.z}{iso.a}"
        name = ISOTOPE_NAMES.get(za_key, f"Z={iso.z}, A={iso.a}")
        
        if i == 0:
            lines.append(f"m{mat_number}    {zaid}  {frac_str}  $ {name}")
        else:
            lines.append(f"       {zaid}  {frac_str}  $ {name}")
    
    return '\n'.join(lines)


def get_element_symbol(z: int) -> str:
    """Get element symbol from atomic number."""
    symbols = {
        1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O",
        9: "F", 10: "Ne", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P",
        16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca", 26: "Fe", 28: "Ni",
        24: "Cr", 29: "Cu", 40: "Zr", 47: "Ag", 79: "Au", 82: "Pb", 92: "U", 94: "Pu"
    }
    return symbols.get(z, f"Z{z}")


def get_preset_names() -> List[str]:
    """Return list of available material preset names."""
    return list(MATERIAL_PRESETS.keys())


def load_preset(preset_name: str) -> Tuple[float, List[Isotope]]:
    """
    Load a material preset.
    
    Returns:
        Tuple of (density, list of Isotope objects)
    """
    if preset_name not in MATERIAL_PRESETS:
        return 1.0, []
    
    preset = MATERIAL_PRESETS[preset_name]
    density = preset["density"]
    isotopes = []
    
    for iso_data in preset["isotopes"]:
        z, a, lib = parse_zaid(iso_data["zaid"])
        isotopes.append(Isotope(
            zaid=iso_data["zaid"],
            z=z,
            a=a,
            library=lib,
            weight_fraction=iso_data["weight_fraction"],
            atomic_weight=iso_data["atomic_weight"]
        ))
    
    return density, isotopes
