"""
NeutronFlow: MCNP Tally & Material Manager v2

A Streamlit application for nuclear data processing with three tabs:
1. Automated Input Validator
2. Spectral Tally Visualizer  
3. Macroscopic Cross-Section Mixer
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
from io import StringIO

# Import custom modules
from parsers.mcnp_input import parse_input_deck, validate_geometry, ValidationError, ErrorSeverity
from parsers.mcnp_output import parse_f4_tally, calculate_lethargy_flux, get_available_tallies
from calculators.cross_section import (
    parse_zaid, calculate_atom_density, calculate_mixture, generate_material_card,
    Isotope, SIGMA_LIBRARY, ISOTOPE_NAMES, ATOMIC_WEIGHTS, get_element_symbol,
    MATERIAL_PRESETS, get_preset_names, load_preset
)

# Page configuration
st.set_page_config(
    page_title="NeutronFlow: MCNP Manager",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for nuclear/scientific aesthetic
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #00d4ff;
        --secondary-color: #7c3aed;
        --warning-color: #ff6b6b;
        --success-color: #00ff88;
        --bg-dark: #0f0f1a;
        --bg-card: #1a1a2e;
    }
    
    /* Global styles */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #00d4ff 0%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: 2px;
    }
    
    .sub-header {
        color: #888;
        text-align: center;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(26, 26, 46, 0.8);
        padding: 10px;
        border-radius: 15px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 10px;
        color: #888;
        padding: 10px 20px;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d4ff 0%, #7c3aed 100%);
        color: white !important;
    }
    
    /* Card styling */
    .info-card {
        background: rgba(26, 26, 46, 0.9);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
    }
    
    /* Error alert styling - Critical */
    .error-critical {
        background: linear-gradient(135deg, rgba(255, 107, 107, 0.2) 0%, rgba(255, 107, 107, 0.1) 100%);
        border: 1px solid #ff6b6b;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .error-critical h4 {
        color: #ff6b6b;
        margin: 0 0 0.5rem 0;
    }
    
    /* Warning styling */
    .error-warning {
        background: linear-gradient(135deg, rgba(255, 193, 7, 0.2) 0%, rgba(255, 193, 7, 0.1) 100%);
        border: 1px solid #ffc107;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .error-warning h4 {
        color: #ffc107;
        margin: 0 0 0.5rem 0;
    }
    
    /* Info styling */
    .error-info {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.2) 0%, rgba(0, 212, 255, 0.1) 100%);
        border: 1px solid #00d4ff;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .error-info h4 {
        color: #00d4ff;
        margin: 0 0 0.5rem 0;
    }
    
    /* Success styling */
    .success-box {
        background: linear-gradient(135deg, rgba(0, 255, 136, 0.2) 0%, rgba(0, 255, 136, 0.1) 100%);
        border: 1px solid #00ff88;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    /* Input styling */
    .stTextArea textarea {
        background-color: #1a1a2e !important;
        border: 1px solid rgba(0, 212, 255, 0.3) !important;
        border-radius: 10px !important;
        color: #e0e0e0 !important;
        font-family: 'Monaco', 'Menlo', monospace !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #7c3aed 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(0, 212, 255, 0.4);
    }
    
    /* Metric styling */
    .metric-container {
        background: rgba(26, 26, 46, 0.9);
        border: 1px solid rgba(124, 58, 237, 0.3);
        border-radius: 15px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d4ff 0%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        color: #888;
        font-size: 0.85rem;
    }
    
    /* Code block styling */
    .code-output {
        background-color: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem;
        font-family: 'Monaco', 'Menlo', monospace;
        color: #00ff88;
        white-space: pre-wrap;
        overflow-x: auto;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: rgba(26, 26, 46, 0.95);
    }
    
    /* DataFrame styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


def main():
    # Sidebar with app info
    with st.sidebar:
        st.markdown("### ⚛️ NeutronFlow v2")
        st.markdown("---")
        st.markdown("**Features:**")
        st.markdown("• Input deck validation")
        st.markdown("• Tally visualization")
        st.markdown("• Cross-section mixing")
        st.markdown("---")
        st.markdown("**v2 Updates:**")
        st.markdown("• Consecutive blank line detection")
        st.markdown("• Material ID validation")
        st.markdown("• 20+ isotope library")
        st.markdown("• 8 material presets")
        st.markdown("• Mean free path calc")
    
    # Header
    st.markdown('<h1 class="main-header">⚛️ NeutronFlow</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">MCNP Tally & Material Manager v2</p>', unsafe_allow_html=True)
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs([
        "🔍 Input Validator",
        "📊 Spectral Tally Visualizer", 
        "⚗️ Cross-Section Mixer"
    ])
    
    with tab1:
        render_input_validator()
    
    with tab2:
        render_tally_visualizer()
    
    with tab3:
        render_cross_section_mixer()


def render_input_validator():
    """Render the MCNP Input Validator tab."""
    st.markdown("### 🔍 Automated Input Validator")
    st.markdown("Paste your MCNP input deck below to validate geometry, materials, and format.")
    
    # Sample input with errors for demonstration
    sample_input = """Example MCNP Input Deck
c Cell Cards
1 1 -2.7 -1 2 -3 imp:n=1  $ Aluminum block
2 2 -8.96 -4 5 -6 imp:n=1  $ Copper region
3 0 1:-2:3:4:-5:6 imp:n=0  $ Void outside

c Surface Cards
1 px 10
2 px -10
3 py 5
4 pz 0
5 pz -20
6 py 15

c Data Cards
m1 13027.80c 1.0  $ Aluminum
m2 29063.80c 0.6917
     29065.80c 0.3083  $ Copper
sdef pos=0 0 0
nps 100000"""
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        input_text = st.text_area(
            "MCNP Input Deck",
            value=sample_input,
            height=400,
            key="mcnp_input",
            help="Paste your MCNP input deck here"
        )
        
        validate_btn = st.button("🔬 Validate Input", type="primary", key="validate_btn")
    
    with col2:
        st.markdown("#### 📋 Quick Reference")
        st.markdown("""
        <div class="info-card">
            <b>MCNP Input Structure:</b><br><br>
            1️⃣ <b>Title Card</b> - First line<br>
            2️⃣ <b>Cell Cards</b> - Geometry definitions<br>
            ⬜ <i>Single blank line</i><br>
            3️⃣ <b>Surface Cards</b> - Surface definitions<br>
            ⬜ <i>Single blank line</i><br>
            4️⃣ <b>Data Cards</b> - Materials, sources, tallies
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-card">
            <b>⚠️ Common Errors Detected:</b><br><br>
            🚨 Consecutive blank lines<br>
            🚨 Undefined surface references<br>
            🚨 Undefined material references<br>
            🚨 Duplicate cell/surface IDs
        </div>
        """, unsafe_allow_html=True)
    
    if validate_btn and input_text:
        st.markdown("---")
        
        # Parse and validate
        deck, errors = validate_geometry(input_text)
        
        # Display parsed blocks
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 🧱 Cell Cards")
            st.markdown(f'<div class="info-card">', unsafe_allow_html=True)
            st.markdown(f"**Found {len(deck.cells)} cell(s)**")
            if deck.raw_cells:
                st.code(deck.raw_cells, language="text")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### 📐 Surface Cards")
            st.markdown(f'<div class="info-card">', unsafe_allow_html=True)
            st.markdown(f"**Found {len(deck.surfaces)} surface(s)**")
            if deck.raw_surfaces:
                st.code(deck.raw_surfaces, language="text")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown("#### 📊 Data Cards")
            st.markdown(f'<div class="info-card">', unsafe_allow_html=True)
            st.markdown(f"**Found {len(deck.data)} data card(s)**")
            if deck.raw_data:
                st.code(deck.raw_data, language="text")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Display validation results
        st.markdown("---")
        st.markdown("### ✅ Validation Results")
        
        if errors:
            # Count by severity
            critical = [e for e in errors if e.severity == ErrorSeverity.CRITICAL]
            warnings = [e for e in errors if e.severity == ErrorSeverity.WARNING]
            info = [e for e in errors if e.severity == ErrorSeverity.INFO]
            
            if critical:
                st.error(f"🚨 Found {len(critical)} critical error(s)")
            if warnings:
                st.warning(f"⚠️ Found {len(warnings)} warning(s)")
            
            for error in errors:
                if error.severity == ErrorSeverity.CRITICAL:
                    icon = "🚨"
                    css_class = "error-critical"
                elif error.severity == ErrorSeverity.WARNING:
                    icon = "⚠️"
                    css_class = "error-warning"
                else:
                    icon = "ℹ️"
                    css_class = "error-info"
                
                line_info = f" (Line {error.line_number})" if error.line_number else ""
                st.markdown(f"""
                <div class="{css_class}">
                    <h4>{icon} {error.error_type}{line_info}</h4>
                    <p>{error.message}</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-box">
                <h4>✅ All Validations Passed</h4>
                <p>No format errors, geometry errors, or material errors detected.</p>
            </div>
            """, unsafe_allow_html=True)


def render_tally_visualizer():
    """Render the Spectral Tally Visualizer tab."""
    st.markdown("### 📊 Spectral Tally Visualizer")
    st.markdown("Upload an MCNP output file to visualize F4 flux tally spectra.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload MCNP Output File",
            type=['txt', 'out', 'o', 'mctal'],
            help="Upload a text-format MCNP output file containing tally results"
        )
    
    with col2:
        st.markdown("#### 📋 Supported Formats")
        st.markdown("""
        <div class="info-card">
            • Standard MCNP output (.out, .o)<br>
            • Text format tally files<br>
            • F4 (cell flux) tallies<br>
            • Energy-binned spectra
        </div>
        """, unsafe_allow_html=True)
    
    # Demo data option
    use_demo = st.checkbox("📝 Use demo tally data", value=True)
    
    if use_demo:
        demo_output = generate_demo_tally_data()
        file_content = demo_output
        st.info("Using demonstration tally data for visualization")
    elif uploaded_file:
        file_content = uploaded_file.read().decode('utf-8', errors='ignore')
    else:
        file_content = None
    
    if file_content:
        # Get available tallies
        available_tallies = get_available_tallies(file_content)
        
        # Tally selector if multiple available
        selected_tally = None
        if len(available_tallies) > 1:
            selected_tally = st.selectbox(
                "Select Tally",
                options=available_tallies,
                format_func=lambda x: f"Tally {x}"
            )
        
        # Parse tally data
        df = parse_f4_tally(file_content, tally_number=selected_tally)
        
        if df.empty:
            st.warning("No tally data found in the file. Please check the format.")
            return
        
        # Calculate lethargy flux
        df = calculate_lethargy_flux(df)
        
        st.markdown("---")
        
        # Display data table
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("#### 📋 Extracted Tally Data")
            
            display_df = df[['energy', 'flux', 'rel_error']].copy()
            display_df.columns = ['Energy (MeV)', 'Flux', 'Rel. Error']
            
            st.dataframe(
                display_df.style.format({
                    'Energy (MeV)': '{:.4e}',
                    'Flux': '{:.4e}',
                    'Rel. Error': '{:.4f}'
                }),
                height=400
            )
            
            # Download button for CSV
            csv = display_df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name="tally_data.csv",
                mime="text/csv"
            )
            
            # Summary metrics
            st.markdown("#### 📊 Summary")
            met_col1, met_col2 = st.columns(2)
            with met_col1:
                st.metric("Energy Bins", len(df))
            with met_col2:
                st.metric("Max Flux", f"{df['flux'].max():.2e}")
        
        with col2:
            st.markdown("#### 📈 Flux per Unit Lethargy Spectrum")
            
            fig = create_lethargy_plot(df)
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("🎨 Plot Options"):
                show_errors = st.checkbox("Show error bars", value=True)
                log_y = st.checkbox("Log Y-axis", value=True)
                log_x = st.checkbox("Log X-axis", value=True)
                
                if show_errors or not log_y or not log_x:
                    fig = create_lethargy_plot(df, show_errors=show_errors, log_x=log_x, log_y=log_y)
                    st.plotly_chart(fig, use_container_width=True, key="custom_plot")


def create_lethargy_plot(df, show_errors=True, log_x=True, log_y=True):
    """Create an interactive Plotly plot for flux per unit lethargy."""
    
    plot_df = df[df['flux_per_lethargy'] > 0].copy()
    
    if plot_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No valid data for plotting", showarrow=False)
        return fig
    
    if show_errors:
        error_y = dict(
            type='data',
            array=plot_df['flux_per_lethargy'] * plot_df['rel_error'],
            visible=True,
            color='rgba(0, 212, 255, 0.5)'
        )
    else:
        error_y = None
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=plot_df['energy_mid'],
        y=plot_df['flux_per_lethargy'],
        mode='lines+markers',
        name='Flux/Lethargy',
        line=dict(color='#00d4ff', width=2),
        marker=dict(size=6, color='#7c3aed'),
        error_y=error_y,
        hovertemplate=(
            '<b>Energy:</b> %{x:.3e} MeV<br>'
            '<b>Flux/Lethargy:</b> %{y:.3e}<br>'
            '<extra></extra>'
        )
    ))
    
    fig.update_layout(
        title=dict(
            text='Flux per Unit Lethargy vs Energy',
            font=dict(size=18, color='#e0e0e0')
        ),
        xaxis=dict(
            title='Energy (MeV)',
            type='log' if log_x else 'linear',
            gridcolor='rgba(255,255,255,0.1)',
            showgrid=True,
            color='#888'
        ),
        yaxis=dict(
            title='Flux per Unit Lethargy',
            type='log' if log_y else 'linear',
            gridcolor='rgba(255,255,255,0.1)',
            showgrid=True,
            color='#888'
        ),
        plot_bgcolor='rgba(15, 15, 26, 0.9)',
        paper_bgcolor='rgba(26, 26, 46, 0.9)',
        font=dict(color='#e0e0e0'),
        hovermode='x unified',
        showlegend=False,
        margin=dict(l=60, r=30, t=50, b=50)
    )
    
    return fig


def generate_demo_tally_data():
    """Generate demonstration tally output data."""
    return """1mcnp     version 6     probid =  01/01/24 12:00:00 
 
 NeutronFlow Demo - F4 Tally Example

1tally        4        nps =     1000000
           tally type 4    track length estimate of particle flux.                   
           particle(s): neutron

           this tally is modified by a dose function.

 cell  1
      energy
       1.0000E-11   0.00000E+00 0.0000
       1.0000E-09   2.45893E-06 0.0823
       1.0000E-08   8.92341E-06 0.0456
       1.0000E-07   3.24521E-05 0.0312
       1.0000E-06   8.76234E-05 0.0245
       1.0000E-05   2.34521E-04 0.0198
       1.0000E-04   5.67892E-04 0.0167
       1.0000E-03   1.23456E-03 0.0134
       1.0000E-02   2.89012E-03 0.0112
       1.0000E-01   5.43210E-03 0.0098
       1.0000E+00   3.21098E-03 0.0087
       2.0000E+00   1.87654E-03 0.0095
       5.0000E+00   8.76543E-04 0.0123
       1.0000E+01   2.34567E-04 0.0178
       2.0000E+01   4.56789E-05 0.0256
      total         2.47832E-02 0.0045
"""


def render_cross_section_mixer():
    """Render the Cross-Section Mixer tab."""
    st.markdown("### ⚗️ Macroscopic Cross-Section Mixer")
    st.markdown("Calculate atom densities and generate MCNP material cards.")
    
    # Initialize session state
    if 'isotopes' not in st.session_state:
        st.session_state.isotopes = []
    if 'bulk_density' not in st.session_state:
        st.session_state.bulk_density = 1.0
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("#### 🧪 Material Presets")
        
        preset_names = ["-- Select Preset --"] + get_preset_names()
        selected_preset = st.selectbox("Load Common Material", preset_names)
        
        if selected_preset != "-- Select Preset --":
            if st.button("📦 Load Preset", key="load_preset"):
                density, isotopes = load_preset(selected_preset)
                st.session_state.isotopes = isotopes
                st.session_state.bulk_density = density
                st.rerun()
        
        st.markdown("---")
        st.markdown("#### ➕ Add Isotopes")
        
        # Quick add from library - expanded list
        st.markdown("**Quick Add from Library:**")
        
        quick_isotopes = [
            ("1001.80c", "H-1", 1.00784),
            ("8016.80c", "O-16", 15.99491),
            ("6012.80c", "C-12", 12.00000),
            ("5010.80c", "B-10", 10.01294),
            ("26056.80c", "Fe-56", 55.93494),
            ("40090.80c", "Zr-90", 89.90470),
            ("92235.80c", "U-235", 235.04393),
            ("92238.80c", "U-238", 238.05079),
            ("94239.80c", "Pu-239", 239.05216),
        ]
        
        # Display in 3 columns
        lib_cols = st.columns(3)
        for i, (zaid, name, aw) in enumerate(quick_isotopes):
            col_idx = i % 3
            with lib_cols[col_idx]:
                if st.button(f"➕ {name}", key=f"quick_{zaid}"):
                    try:
                        z, a, lib = parse_zaid(zaid)
                        new_iso = Isotope(
                            zaid=zaid, z=z, a=a, library=lib,
                            weight_fraction=0.0, atomic_weight=aw
                        )
                        st.session_state.isotopes.append(new_iso)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
        
        st.markdown("---")
        
        # Manual add
        st.markdown("**Manual Entry:**")
        add_cols = st.columns([2, 2, 2, 1])
        
        with add_cols[0]:
            new_zaid = st.text_input("ZAID", value="92235.80c", help="e.g., 92235.80c")
        with add_cols[1]:
            new_aw = st.number_input("Atomic Weight", value=235.04, min_value=1.0, max_value=300.0)
        with add_cols[2]:
            new_wf = st.number_input("Weight Fraction", value=0.0, min_value=0.0, max_value=1.0, step=0.01)
        with add_cols[3]:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➕ Add", type="primary"):
                try:
                    z, a, lib = parse_zaid(new_zaid)
                    new_iso = Isotope(
                        zaid=new_zaid, z=z, a=a, library=lib,
                        weight_fraction=new_wf, atomic_weight=new_aw
                    )
                    st.session_state.isotopes.append(new_iso)
                    st.rerun()
                except Exception as e:
                    st.error(f"Error parsing ZAID: {e}")
    
    with col2:
        st.markdown("#### 🔧 Material Properties")
        
        bulk_density = st.number_input(
            "Bulk Density (g/cm³)",
            value=st.session_state.bulk_density,
            min_value=0.001,
            max_value=25.0,
            step=0.1,
            help="Total material density"
        )
        st.session_state.bulk_density = bulk_density
        
        mat_number = st.number_input(
            "Material Number",
            value=1,
            min_value=1,
            max_value=99999,
            help="MCNP material card number"
        )
        
        use_atom_frac = st.checkbox(
            "Use Atom Fractions",
            value=False,
            help="Generate card with atom fractions instead of weight fractions"
        )
    
    st.markdown("---")
    
    # Display current isotopes
    if st.session_state.isotopes:
        st.markdown("#### 📋 Current Mixture Composition")
        
        # Create display data
        for i, iso in enumerate(st.session_state.isotopes):
            za_key = f"{iso.z}{iso.a:03d}" if iso.a < 1000 else f"{iso.z}{iso.a}"
            name = ISOTOPE_NAMES.get(za_key, f"{get_element_symbol(iso.z)}-{iso.a}")
            
            cols = st.columns([2, 2, 2, 2, 1])
            
            with cols[0]:
                st.text(f"🔹 {name}")
            with cols[1]:
                st.text(f"ZAID: {iso.zaid}")
            with cols[2]:
                st.text(f"AW: {iso.atomic_weight:.4f}")
            with cols[3]:
                new_wf = st.number_input(
                    "WF",
                    value=iso.weight_fraction,
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    key=f"wf_{i}",
                    label_visibility="collapsed"
                )
                st.session_state.isotopes[i].weight_fraction = new_wf
            with cols[4]:
                if st.button("🗑️", key=f"del_{i}"):
                    st.session_state.isotopes.pop(i)
                    st.rerun()
        
        # Action buttons
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            if st.button("⚖️ Normalize"):
                total = sum(iso.weight_fraction for iso in st.session_state.isotopes)
                if total > 0:
                    for iso in st.session_state.isotopes:
                        iso.weight_fraction /= total
                    st.rerun()
        with col2:
            if st.button("🗑️ Clear All"):
                st.session_state.isotopes = []
                st.rerun()
        
        # Weight fraction check
        total_wf = sum(iso.weight_fraction for iso in st.session_state.isotopes)
        if abs(total_wf - 1.0) > 0.001 and total_wf > 0:
            st.warning(f"⚠️ Weight fractions sum to {total_wf:.4f} (should be 1.0)")
        
        st.markdown("---")
        
        # Calculate button
        if st.button("🔬 Calculate Cross-Sections", type="primary"):
            results = calculate_mixture(st.session_state.isotopes, bulk_density)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📊 Calculation Results")
                
                result_data = []
                for r in results:
                    za_key = f"{r.isotope.z}{r.isotope.a:03d}" if r.isotope.a < 1000 else f"{r.isotope.z}{r.isotope.a}"
                    name = ISOTOPE_NAMES.get(za_key, f"{get_element_symbol(r.isotope.z)}-{r.isotope.a}")
                    
                    mfp_str = f"{r.mean_free_path:.4f}" if r.mean_free_path < 1e10 else "∞"
                    
                    result_data.append({
                        'Isotope': name,
                        'N (at/b-cm)': f"{r.atom_density:.4e}",
                        'σ (b)': f"{r.micro_xs:.2f}",
                        'Σ (cm⁻¹)': f"{r.macro_xs:.4e}",
                        'λ (cm)': mfp_str
                    })
                
                result_df = pd.DataFrame(result_data)
                st.dataframe(result_df, hide_index=True)
                
                # Download CSV
                csv = result_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name="cross_section_results.csv",
                    mime="text/csv"
                )
                
                # Total macroscopic cross-section and mean free path
                total_sigma = sum(r.macro_xs for r in results)
                total_mfp = 1.0 / total_sigma if total_sigma > 0 else float('inf')
                
                met_col1, met_col2 = st.columns(2)
                with met_col1:
                    st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-value">{total_sigma:.4e} cm⁻¹</div>
                        <div class="metric-label">Total Σ</div>
                    </div>
                    """, unsafe_allow_html=True)
                with met_col2:
                    mfp_display = f"{total_mfp:.4f}" if total_mfp < 1e10 else "∞"
                    st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-value">{mfp_display} cm</div>
                        <div class="metric-label">Mean Free Path (λ)</div>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("#### 📝 MCNP Material Card")
                
                mat_card = generate_material_card(results, mat_number, use_atom_frac)
                
                st.markdown(f'<div class="code-output">{mat_card}</div>', unsafe_allow_html=True)
                st.code(mat_card, language="text")
                st.info("💡 Copy the material card above and paste into your MCNP input deck")
    
    else:
        st.info("👆 Add isotopes using presets, quick buttons, or manual entry above")
        
        # Show available isotopes in library
        st.markdown("#### 📚 Available Cross-Section Library")
        lib_data = []
        for za, sigma in sorted(SIGMA_LIBRARY.items()):
            name = ISOTOPE_NAMES.get(za, za)
            lib_data.append({
                'Isotope': name,
                'ZA': za,
                'σ_total (barns)': sigma
            })
        
        st.dataframe(pd.DataFrame(lib_data), hide_index=True)


if __name__ == "__main__":
    main()
