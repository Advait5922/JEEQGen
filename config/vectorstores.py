"""
Vectorstore and subject-topic mappings used by the RAG retrieval agent.
"""

import os

# ── ChromaDB path resolution ──────────────────────────────────────────────────
# Priority:
#   1. CHROMA_DB_PATH env var (explicit override, e.g. in .env)
#   2. Local  data/chroma_db/  (populated when running from JEEQGen_v2)
#   3. Sibling JEEQGen/chroma_db/ (original location — used automatically when
#      JEEQGen_v2/data/chroma_db is empty/absent, so no manual copy needed)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOCAL_DB     = os.path.join(_PROJECT_ROOT, "data", "chroma_db")
_REPO_DB      = os.path.join(_PROJECT_ROOT, "chroma_db")
# Sibling: …/JEEQGen_v2/../JEEQGen/chroma_db
_SIBLING_DB   = os.path.join(os.path.dirname(_PROJECT_ROOT), "JEEQGen", "chroma_db")

def _resolve_db_path() -> str:
    env = os.environ.get("CHROMA_DB_PATH", "").strip()
    if env:
        return env
    # Use local path if it already contains data (any subdirectory present)
    if os.path.isdir(_LOCAL_DB) and any(
        os.path.isdir(os.path.join(_LOCAL_DB, d))
        for d in os.listdir(_LOCAL_DB)
        if not d.startswith(".")
    ):
        return _LOCAL_DB
    if os.path.isdir(_REPO_DB) and any(
        os.path.isdir(os.path.join(_REPO_DB, d))
        for d in os.listdir(_REPO_DB)
        if not d.startswith(".")
    ):
        return _REPO_DB
    if os.path.isdir(_SIBLING_DB):
        return _SIBLING_DB
    return _LOCAL_DB  # fall through; retriever will emit a clear error

BASE_DB_PATH = _resolve_db_path()
print(f"[config.vectorstores] chroma_db path = {BASE_DB_PATH}")

SUBJECT_FOLDERS = {
    "Physics":   "Physics_vecs",
    "Maths":     "Maths_vecs",
    "Chemistry": "Chemistry_vecs",
}

CHEMISTRY_SUBFOLDERS = {
    "Organic":   "Organic_vecs",
    "Inorganic": "Inorganic_vecs",
    "Physical":  "Physical_vecs",
}

VECTORSTORES = {
    "Physics": [
        "1_Physical_Fundamentals_of_Mechanics_pdf",
        "2_Thermodynamics_and_Molecular_Physics_pdf",
        "3_Electrodynamics_pdf",
        "4_Oscillations_and_Waves_pdf",
        "5_Optics_pdf",
        "6_Atomic_and_Nuclear_Physics_pdf",
    ],
    "Maths": [
        "1_Calculus_pdf",
        "2_Algebra_pdf",
        "3_Coordinate_Geometry_pdf",
        "4_Trigonometry_pdf",
        "5_Vector_3D_pdf",
    ],
    "Organic": [
        "1_GOC_pdf",
        "2_Hydrocarbons_pdf",
        "3_Haloalkanes_Haloarenes_pdf",
        "4_Alcohols_Phenols_Ethers_pdf",
        "5_Alde_Keto_Carbox_pdf",
        "6_Amines_pdf",
        "7_Polymers_pdf",
        "8_Biomolecules_pdf",
    ],
    "Inorganic": [
        "1_Structure_of_Atom_IOC_pdf",
        "2_Classification_of_Elements_and_Periodicity_in_Pr",
        "3_Chemical_Bonding_IOC_pdf",
        "4_s_block_pdf",
        "5_p_block_pdf",
        "6_DnF_Block_pdf",
        "7_Coordination_Compounds_pdf",
        "8_Hydrogen_pdf",
        "9_Redox_Reactions_pdf",
        "10_Environ_Chem_pdf",
    ],
    "Physical": [
        "1_Basic_Concepts_of_Chem_pdf",
        "2_Structure_Of_Atom_pdf",
        "3_States_of_Matter_pdf",
        "4_Thermodynamics_pdf",
        "5_Equilibrium_pdf",
        "6_Redox_Reactions_pdf",
        "7_Solid_State_pdf",
        "8_Liquid_Solutions_pdf",
        "9_Electrochemistry_pdf",
        "10_Chemical_Kinetics_pdf",
        "11_Surface_Chem_pdf",
    ],
}

TOPIC_TO_VECTORSTORE = {
    "Physics": {
        "kinematics":     ["1_Physical_Fundamentals_of_Mechanics_pdf"],
        "momentum":       ["1_Physical_Fundamentals_of_Mechanics_pdf"],
        "thermodynamics": ["2_Thermodynamics_and_Molecular_Physics_pdf"],
        "electrodynamics": ["3_Electrodynamics_pdf"],
        "oscillations":   ["4_Oscillations_and_Waves_pdf"],
        "waves":          ["4_Oscillations_and_Waves_pdf"],
        "optics":         ["5_Optics_pdf"],
        "atomic":         ["6_Atomic_and_Nuclear_Physics_pdf"],
        "nuclear":        ["6_Atomic_and_Nuclear_Physics_pdf"],
    },
    "Maths": {
        "calculus":       ["1_Calculus_pdf"],
        "integration":    ["1_Calculus_pdf"],
        "integral":       ["1_Calculus_pdf"],
        "algebra":        ["2_Algebra_pdf"],
        "geometry":       ["3_Coordinate_Geometry_pdf"],
        "trigonometry":   ["4_Trigonometry_pdf"],
        "vector":         ["5_Vector_3D_pdf"],
        "3d":             ["5_Vector_3D_pdf"],
    },
    "Organic": {
        "goc":            ["1_GOC_pdf"],
        "hydrocarbons":   ["2_Hydrocarbons_pdf"],
        "haloalkanes":    ["3_Haloalkanes_Haloarenes_pdf"],
        "haloareanes":    ["3_Haloalkanes_Haloarenes_pdf"],
        "alcohols":       ["4_Alcohols_Phenols_Ethers_pdf"],
        "phenols":        ["4_Alcohols_Phenols_Ethers_pdf"],
        "ethers":         ["4_Alcohols_Phenols_Ethers_pdf"],
        "aldehydes":      ["5_Alde_Keto_Carbox_pdf"],
        "ketones":        ["5_Alde_Keto_Carbox_pdf"],
        "carboxylic":     ["5_Alde_Keto_Carbox_pdf"],
        "amines":         ["6_Amines_pdf"],
        "polymers":       ["7_Polymers_pdf"],
        "biomolecules":   ["8_Biomolecules_pdf"],
    },
    "Inorganic": {
        "atom":           ["1_Structure_of_Atom_IOC_pdf"],
        "periodicity":    ["2_Classification_of_Elements_and_Periodicity_in_Pr"],
        "bonding":        ["3_Chemical_Bonding_IOC_pdf"],
        "s-block":        ["4_s_block_pdf"],
        "p-block":        ["5_p_block_pdf"],
        "d-block":        ["6_DnF_Block_pdf"],
        "f-block":        ["6_DnF_Block_pdf"],
        "coordination":   ["7_Coordination_Compounds_pdf"],
        "hydrogen":       ["8_Hydrogen_pdf"],
        "redox":          ["9_Redox_Reactions_pdf"],
        "environmental":  ["10_Environ_Chem_pdf"],
        "metallurgy":     ["11_Metallurgy_pdf"],
    },
    "Physical": {
        "basic":          ["1_Basic_Concepts_of_Chem_pdf"],
        "atom":           ["2_Structure_Of_Atom_pdf"],
        "states":         ["3_States_of_Matter_pdf"],
        "thermodynamics": ["4_Thermodynamics_pdf"],
        "equilibrium":    ["5_Equilibrium_pdf"],
        "redox":          ["6_Redox_Reactions_pdf"],
        "solid":          ["7_Solid_State_pdf"],
        "solutions":      ["8_Liquid_Solutions_pdf"],
        "electrochemistry": ["9_Electrochemistry_pdf"],
        "kinetics":       ["10_Chemical_Kinetics_pdf"],
        "surface":        ["11_Surface_Chem_pdf"],
    },
}
