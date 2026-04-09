from Bio.PDB import PDBParser, MMCIFParser, Select, PDBIO

# Read PDB/CIF structure
def get_structure(path, auth_chains=False, QUIET=True):
    if path.endswith(".pdb"):
        parser = PDBParser(QUIET=QUIET)
        structure = parser.get_structure(path.split('/')[-1], path)
    elif path.endswith(".cif"):
        parser = MMCIFParser(auth_chains=auth_chains, QUIET=QUIET)
        structure = parser.get_structure(path.split('/')[-1], path)
    else:
        raise ValueError(f"Unsupported PDB file type, {path}")
    return parser, structure


# Save structure in a .pdb file
def save_pdb(structure, path, select=None, preserve_atom_numbering=False):
    if path.endswith(".pdb"):
        io = PDBIO()
        io.set_structure(structure)
    
        if select!=None and isinstance(select, Select):
            io.save(path, select, preserve_atom_numbering=preserve_atom_numbering)
        else:
            io.save(path, preserve_atom_numbering=preserve_atom_numbering)
    else:
        raise ValueError(f"Unsupported output PDB file type, {path}")



import os
import freesasa
import numpy as np

freesasa.Structure.defaultOptions['hetatm'] = True
freesasa.Structure.defaultOptions['skip-unknown'] = False
freesasa.Structure.defaultOptions['halt-at-unknown'] = False

SASA_PDB_SUFFIX = '.sasa.pdb'
INTERFACE_SASA_PDB_SUFFIX = '.interface_sasa.pdb'

SKIP_H = True
HIGH_PREC_SASA = True

INTERFACE_CUTOFF = 4.5  # 4.5 Angstroms, typical for protein-ligand interactions
POCKET_CUTOFF = 6.0     # 6.0 Angstroms, typical for protein pockets (some pocket residues may not on the interface)
assert INTERFACE_CUTOFF < POCKET_CUTOFF, "INTERFACE_CUTOFF should be less than POCKET_CUTOFF"

class ChainSelect(Select):
    """
    Custom Select class to filter atoms and residues:
    - Keep only the specified chain
    - Exclude water molecules (resname HOH)
    - Exclude hydrogen atoms (name starts with 'H')
    """
    def __init__(self, chain_ids, skip_h=SKIP_H):
        self.chain_ids = chain_ids
        self.skip_h = skip_h

    def accept_model(self, model):
        # Only accept the first model (index 0)
        return model.id == 0

    def accept_chain(self, chain):
        return chain.id in self.chain_ids

    def accept_residue(self, residue):
        # Exclude water molecules (HOH)
        return residue.resname != 'HOH'

    def accept_atom(self, atom):
        # Exclude hydrogen atoms
        # return not (atom.element.upper().startswith('H') and self.skip_h)
        return not (atom.element.upper()=='H' and self.skip_h)


def extract_chains_from_structure(structure, qbiolip_id, pdb_id, 
                                    rec_chain_ids, lig_chain_ids,
                                    pdb_dir, skip_h=SKIP_H):
    output_dir = os.path.join(pdb_dir, qbiolip_id)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    else:
        print(f"{output_dir} exists")

    rec_output_path = os.path.join(
        output_dir, 
        # f"{pdb_id}_rec_{rec_chain_ids.replace(';','')}.pdb"
        f"{pdb_id}_rec.pdb"
        )
    save_pdb(structure, rec_output_path, select=ChainSelect(rec_chain_ids, skip_h))
    print(f"Saved {pdb_id} chain {rec_chain_ids} to {rec_output_path}")

    lig_output_path = os.path.join(
        output_dir, 
        # f"{pdb_id}_lig_{lig_chain_ids.replace(';','')}.pdb"
        f"{pdb_id}_lig.pdb"
        )
    save_pdb(structure, lig_output_path, select=ChainSelect(lig_chain_ids, skip_h))
    print(f"Saved {pdb_id} chain {lig_chain_ids} to {lig_output_path}")

    return rec_output_path, lig_output_path


def calculate_sasa(pdb_path, output_path, high_precision=False):
    # Load the protein structure from a PDB file.
    structure = freesasa.Structure(pdb_path)

    # Calculate SASA (probe radius = 1.4 Å).
    if high_precision:
        # L&R calculation (similar output when using high precision)
        result = freesasa.calc(structure,
                                freesasa.Parameters({'algorithm' : freesasa.LeeRichards,
                                                    'n-slices' : 100}))
    else:
        # using the default parameters
        result = freesasa.calc(structure)

    # Save results to .sasa.pdb file. (b_factor == sasa)
    result.write_pdb(output_path)


# Collect all atom coordinates from a structure
def get_atom_coords(chain_model):
    atom_coords = []
    atom_refs = []
    for chain in chain_model.get_chains():
        for res in chain:
            for atom in res:
                atom_coords.append(atom.coord)
                atom_refs.append(atom)
    return np.array(atom_coords), atom_refs


# Annotate interface atoms based on distance cutoff
def annotate_interface_atoms_v2(source_model, target_coords_tree,
                                pocket_cutoff=POCKET_CUTOFF,
                                interface_cutoff=INTERFACE_CUTOFF):
    # First, annotate pocket atoms
    pocket_chain_ids = []
    for chain in source_model.get_chains():
        is_pocket = False
        for res in chain:
            for atom in res:
                dist, _ = target_coords_tree.query(atom.coord, distance_upper_bound=pocket_cutoff)
                
                if 'selected_child' in atom.__dict__:
                    atom.selected_child.occupancy = pocket_cutoff if dist != np.inf else 0.0
                else:
                    atom.occupancy = pocket_cutoff if dist != np.inf else 0.0
                
                if dist <= pocket_cutoff:   # equal to `dist != np.inf`
                    is_pocket = True
        
        # If any atom in the chain is within the pocket cutoff, mark the chain as a pocket
        if is_pocket:
            pocket_chain_ids.append(chain.id)
    
    # Second, annotate interface atoms
    min_dist = interface_cutoff + 1
    for chain in source_model.get_chains():
        for res in chain:
            for atom in res:
                dist, _ = target_coords_tree.query(atom.coord, distance_upper_bound=interface_cutoff)
                
                if dist != np.inf:
                    if 'selected_child' in atom.__dict__:
                        atom.selected_child.occupancy = interface_cutoff
                    else:
                        atom.occupancy = interface_cutoff
                
                if dist < min_dist:
                    min_dist = dist
    
    return min_dist, pocket_chain_ids



import pickle

# Extract data of our interest from structure
OCC_THRESHOLDS = [4.0, 5.0] # ComIN-Base ([4.0, 5.0], 4.5A), ComIN-Large ([4.0, 7.0], 4.5/6.0A)
BFACTOR_THRESHOLD = 0.0     # sasa > 0.0 means surface atom, sasa == 0.0 means buried atom. This can be used to filter out buried atoms that are not on the surface (even if they are close to the other partner). Note that some surface atoms may have sasa == 0.0 due to the resolution of the structure, so we set it to a small value (e.g., 0.1) instead of 0.0.

def extract_surface_atoms_from_structure(
        chain_model, 
        only_interface=True,
        occ_thresholds=OCC_THRESHOLDS,  # [4.0, 5.0] for interface, [4.0, 7.0] for pocket
        bfactor_threshold=BFACTOR_THRESHOLD
        ):
    """
    Return:
        atom_coords: float[natoms, 3]
        atom_types: str[natoms,]
        interface_flags: bool[natoms,]
        # sasa can be added as a node feature
    """
    
    atom_coords = []
    atom_types = []
    interface_flags = []

    for chain in chain_model.get_chains():
        for res in chain:
            for atom in res:
                element = atom.element.upper()
                # ATTENTION!!!
                # atom_name = re.sub('[\d]', '', atom.get_name()) # remove digit
                # if element != atom_name:
                #     print(f"wrong element name: {element} (atom name={atom.get_name()})")
                #     element = atom_name

                coord = atom.get_coord()
                occ = atom.get_occupancy()
                sasa = atom.get_bfactor()

                if sasa > bfactor_threshold:
                    if only_interface:
                        if occ_thresholds[0] < occ < occ_thresholds[1]:
                            atom_coords.append(coord)
                            atom_types.append(element)
                            interface_flags.append(True)
                    else:   #! (All surface atoms) This can be used for binding site prediction.
                        atom_coords.append(coord)
                        atom_types.append(element)
                        interface_flags.append(occ_thresholds[0] < occ < occ_thresholds[1])
    
    # Convert list to numpy array
    atom_coords = np.array(atom_coords)
    atom_types = np.array(atom_types)
    interface_flags = np.array(interface_flags)

    return atom_coords, atom_types, interface_flags


# Save and load via .pkl format
def write_pkl(items, pkl_dir, pkl_filename):
    if not os.path.exists(pkl_dir):
        os.makedirs(pkl_dir)

    if pkl_filename.endswith('.pkl'):
        out_path = os.path.join(pkl_dir, pkl_filename)
        with open(out_path, 'wb') as f:
            pickle.dump(items, f)
        print(f"Data written to {out_path}")
    else:
        raise ValueError(f"Unsupported pkl file type, {pkl_filename}")


def read_pkl(pkl_dir, pkl_filename):
    if not os.path.exists(pkl_dir):
        raise FileNotFoundError(f"Directory {pkl_dir} does not exist")

    if pkl_filename.endswith('.pkl'):
        out_path = os.path.join(pkl_dir, pkl_filename)
        with open(out_path, 'rb') as f:
            items = pickle.load(f)
        print(f"Data read from {out_path}")
        return items
    else:
        raise ValueError(f"Unsupported pkl file type, {pkl_filename}")
