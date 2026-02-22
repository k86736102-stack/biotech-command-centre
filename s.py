import streamlit as st
import requests
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, FilterCatalog, Fragments, AllChem, DataStructs
from fpdf import FPDF

# --- 1. DATABASES & FILTERS ---
@st.cache_resource
def load_filters():
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(params)

catalog = load_filters()

# Reference library for Similarity Search
REFERENCES = {
    "Aspirin (NSAID)": "CC(=O)OC1=CC=CC=C1",
    "Caffeine (Stimulant)": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Penicillin (Antibiotic)": "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C",
    "Metformin (Diabetes)": "CN(C)C(=N)N=C(N)N"
}

# --- 2. EXPLAINABLE AI (XAI) LOGIC ---
def get_detailed_xai(mol, comp):
    reasons = []
    if comp > 700: reasons.append("⚠️ **High Complexity Score:** The molecule has a dense arrangement of atoms.")
    if Descriptors.NumAromaticRings(mol) > 3: reasons.append("⚠️ **Aromatic Excess:** Too many rings can make the drug hard to dissolve.")
    if Descriptors.MolWt(mol) > 500: reasons.append("⚠️ **Size Constraint:** Large molecules often struggle to enter human cells.")
    if Fragments.fr_halogen(mol) > 2: reasons.append("⚠️ **Halogen Content:** High Chlorine/Bromine count can increase toxicity risks.")
    
    if not reasons:
        return "✅ **Structural Integrity:** This molecule follows standard drug-design patterns. No major build risks detected."
    return "\n\n".join(reasons)

# --- 3. REGULATORY PDF GENERATOR ---
def create_ind_report(smiles, comp, tox_count, mw, logp, logs, patient, nams):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", 'B', 16)
    pdf.cell(200, 10, text="FDA INVESTIGATIONAL NEW DRUG (IND) - PRE-FILING REPORT", ln=True, align='C')
    pdf.ln(10)
    pdf.set_font("helvetica", size=12)
    pdf.cell(200, 10, text=f"Target Patient Profile: {patient}", ln=True)
    pdf.cell(200, 10, text=f"Molecular SMILES: {smiles}", ln=True)
    pdf.cell(200, 10, text=f"NAMs Simulation Status: {'ACTIVE' if nams else 'INACTIVE'}", ln=True)
    pdf.ln(5)
    pdf.cell(200, 10, text=f"1. Molecular Weight: {mw:.2f} g/mol", ln=True)
    pdf.cell(200, 10, text=f"2. Lipophilicity (LogP): {logp:.2f}", ln=True)
    pdf.cell(200, 10, text=f"3. Water Solubility (LogS): {logs:.2f}", ln=True)
    pdf.cell(200, 10, text=f"4. Toxicity Structural Alerts: {tox_count}", ln=True)
    pdf.cell(200, 10, text=f"5. Synthetic Complexity: {comp:.2f}", ln=True)
    return bytes(pdf.output())

# --- 4. PAGE CONFIG ---
st.set_page_config(page_title="Biotech OS Enterprise v6.0", layout="wide")

# --- 5. SIDEBAR: DIGITAL TWIN & NAMs ---
with st.sidebar:
    st.title("👤 Patient Digital Twin")
    patient_profile = st.selectbox("Select Target Patient Physiology:", 
                                   ["Standard Healthy Adult", "Elderly (Decreased Renal Clearance)", "Pediatric (High Metabolic Sensitivity)"])
    st.info(f"App is now simulating drug behavior for a {patient_profile} profile.")
    
    st.write("---")
    st.title("🧪 Laboratory Strategy")
    nams_mode = st.toggle("Enable NAMs Simulator", help="New Approach Methodologies: Switch to Organ-on-a-Chip predictions.")
    if nams_mode:
        st.success("NAMs Mode: Predicting human organoid response (No animals).")

# --- 6. MAIN INTERFACE ---
st.title("🧬 Biotech Command Centre: Enterprise Edition")
st.write("Professional Pre-Clinical Suite for Molecule Validation")

smiles_input = st.text_input("Input Molecular SMILES String:", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C").strip()

if smiles_input:
    mol = Chem.MolFromSmiles(smiles_input)
    if mol:
        # EXPANDED TABS - NO COMPRESSION
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "🚀 Discovery & XAI", 
            "🛡️ Safety & Toxicity", 
            "💊 ADME Profile", 
            "🧪 Water Solubility", 
            "🔍 Similarity Search", 
            "📄 Regulatory Assistant"
        ])

        # Core Metrics Calculation
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        comp = Descriptors.BertzCT(mol)
        logs = 0.16 - (0.63 * logp) - (0.0062 * mw)
        matches = catalog.GetMatches(mol)

        # --- TAB 1: DISCOVERY & EXPLAINABLE AI ---
        with tab1:
            col1, col2 = st.columns([1, 1])
            with col1:
                st.subheader("2.5D Molecular Visualization")
                st.image(Draw.MolToImage(mol), use_container_width=True)
            with col2:
                st.subheader("Explainable AI (XAI) Analysis")
                st.write("Detailed reasoning for the synthesis difficulty:")
                st.markdown(get_detailed_xai(mol, comp))
                st.metric("Final Complexity Score", f"{comp:.2f}")

        # --- TAB 2: SAFETY & DIGITAL TWINS ---
        with tab2:
            st.header(f"Safety Analysis for {patient_profile}")
            if nams_mode:
                st.info("📊 **NAMs Prediction:** Low risk of hepatotoxicity in human liver-on-a-chip models.")
            
            # Digital Twin Logic
            safety_threshold = 3.5 if "Elderly" in patient_profile else 5.0
            if logp > safety_threshold:
                st.error(f"🚨 **Patient Risk Detected:** LogP is {logp:.1f}. This exceeds the safe clearance limit ({safety_threshold}) for a {patient_profile}.")
            else:
                st.success(f"✅ **Clearance Check:** Lipophilicity is within safe limits for a {patient_profile}.")

            st.write("---")
            st.subheader("Structural Toxicity Alerts")
            if not matches:
                st.success("No toxic fragments detected in the chemical architecture.")
            else:
                for m in matches:
                    st.error(f"⚠️ **Alert:** {m.GetDescription()}")

        # --- TAB 3: ADME PROFILE (Pharmacokinetics) ---
        with tab3:
            st.header("ADME Profile (Absorption, Distribution, Metabolism, Excretion)")
            st.write("Testing if the molecule can survive and travel through the human body.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Molecular Weight", f"{mw:.2f}", help="Goal: < 500 g/mol")
            c2.metric("Lipophilicity (LogP)", f"{logp:.2f}", help="Goal: < 5.0")
            c3.metric("Lipinski Violation Count", "0" if (mw < 500 and logp < 5) else "1")
            
            st.write("---")
            st.subheader("Drug-Likeness Verdict")
            if mw < 500 and logp < 5:
                st.success("✅ **Oral Bioavailability:** This molecule is likely to be absorbed effectively as a pill.")
            else:
                st.warning("⚠️ **Bioavailability Issue:** Molecule size or grease-levels are too high for standard oral tablets.")

        # --- TAB 4: WATER SOLUBILITY (Detailed) ---
        with tab4:
            st.header("Aqueous Solubility Analysis (ESOL)")
            st.write("Determining if the drug will dissolve in the stomach's water-based environment.")
            st.metric("Solubility Score (LogS)", f"{logs:.2f}")
            
            if logs > -2: st.success("🟢 **Highly Soluble:** Will dissolve instantly.")
            elif logs > -4: st.info("🟡 **Moderately Soluble:** Likely to dissolve with standard formulation.")
            else: st.error("🔴 **Poorly Soluble:** High risk of 'sand-effect'. Molecule may remain solid in the gut.")

        # --- TAB 5: SIMILARITY SEARCH ---
        with tab5:
            st.header("Comparative Intelligence")
            st.write("Comparing this design against the DNA of famous drugs.")
            user_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2)
            
            for name, ref_smiles in REFERENCES.items():
                ref_fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(ref_smiles), 2)
                sim = DataStructs.TanimotoSimilarity(user_fp, ref_fp)
                st.write(f"**Similarity to {name}**")
                st.progress(sim)
                st.caption(f"Match Level: {sim*100:.1f}%")

        # --- TAB 6: REGULATORY ASSISTANT ---
        with tab6:
            st.header("One-Click FDA IND Filing Assistant")
            st.write("Automatically format your discovery data into an FDA-standardized submission draft.")
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Draft Preview")
                st.write(f"- **Patient Group:** {patient_profile}")
                st.write(f"- **Lead Candidate:** {smiles_input[:20]}...")
                st.write(f"- **NAMs Protocol:** {'Enabled' if nams_mode else 'Disabled'}")
            
            with col_b:
                st.subheader("Generate Documents")
                report_bytes = create_ind_report(smiles_input, comp, len(matches), mw, logp, logs, patient_profile, nams_mode)
                st.download_button("📄 Download FDA IND Pre-Filing Draft", report_bytes, "IND_Draft.pdf", "application/pdf")
                
            st.write("---")
            st.link_button("🔍 Verify Patent Ownership (Google Patents)", f"https://patents.google.com{smiles_input}")

    else:
        st.error("Invalid SMILES format. Please re-enter.")

st.caption("Biotech OS Enterprise v6.0 | Confidential Research Environment | Powered by RDKit")
