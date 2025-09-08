import os
import sys
import numpy as np
import pandas as pd
import networkx as nx
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from collections import defaultdict
import warnings
import itertools

warnings.filterwarnings('ignore')
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

class BiomolecularNetwork:
    def __init__(self,base_dir,pdb_id):
        self.base_dir=base_dir
        self.pdb_id=pdb_id
        self.structure=None
        self.protein_network = None
        self.ligand_network = None
        self.complex_network = None
        self.motif_network = None
        self.ring_motifs = None
        self.residue_info={}

        self.pocket_path = os.path.join(base_dir, pdb_id, f'{pdb_id}_pocket.pdb')
        self.protein_path = os.path.join(base_dir, pdb_id, f'{pdb_id}_protein.pdb')
        self.ligand_sdf = os.path.join(base_dir, pdb_id, f'{pdb_id}_ligand.sdf')
        self.ligand_mol2 = os.path.join(base_dir, pdb_id, f'{pdb_id}_ligand.mol2')

        self.parser=PDBParser(QUIET=True)

    def parse_structure(self):
        self.structure =self.parser.get_structure(self.pdb_id,self.pocket_path)

    def build_protein_network(self,cutoff):
        if not self.structure:
            self.parse_structure()
        residues=[]
        coords=[]
        for model in self.structure:
            for chain in model:
                for res in chain:
                    hetflag, resseq, icode = res.get_id()

                    if hetflag==' ' and res.has_id('CA'):
                        chain_id=chain.get_id()
                        resname=res.get_resname()
                        label =f"{resname}_{chain_id}_{resseq}_protein"

                        residues.append(res)
                        coords.append(res['CA'].get_coord())

                        self.residue_info[label]={
                            'resname':resname,
                            'chain':chain_id,
                            'reseq':resseq
                        }

        coords=np.array(coords)
        n=len(coords)

        G=nx.Graph()
        for i,res in enumerate(residues):
            hetflag,resseq,icode=res.get_id()
            chain_id = res.get_parent().get_id()
            resname=res.get_resname()

            label = f"{resname}_{chain_id}_{resseq}"

            G.add_node(i, label=label, coord=coords[i], type='residue',
                       chain=chain_id, resseq=resseq, resname=resname)

        for i in range(n):
            for j in range(i+1,n):
                dist=np.linalg.norm(coords[i]-coords[j])
                if dist<=cutoff:
                    G.add_edge(i, j, type='residue-residue', distance=dist)

        self.protein_network=G
        return G

    def build_ligand_network(self):
        mol=Chem.MolFromMol2File(self.ligand_mol2,sanitize=True)
        if mol is None:
            suppl=Chem.SDMolSupplier(self.ligand_sdf)
            mol=suppl[0] if suppl else None

        if mol is None:
            raise ValueError(f"无法加载配体文件: {self.ligand_mol2} 或 {self.ligand_sdf}")

        if mol.GetNumConformers() == 0:
            AllChem.EmbedMolecule(mol)

        conf = mol.GetConformer()
        atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        coords = [(conf.GetAtomPosition(i).x,
                   conf.GetAtomPosition(i).y,
                   conf.GetAtomPosition(i).z)
                  for i in range(mol.GetNumAtoms())]

        G=nx.Graph()
        for i ,atom in enumerate(mol.GetAtoms()):
            G.add_node(i,symbol=atom.GetSymbol(),coord=coords[i],type='ligand_atom')

        for bond in mol.GetBonds():
            i=bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            dist=np.linalg.norm(np.array(coords[i])-np.array(coords[j]))
            G.add_edge(i,j,type='bond',distance=dist)

        self.ligand_network=G
        return G

    def build_complex_network(self, rr_cutoff=8.0, pl_cutoff=4.0):
        if not self.structure:
            self.parse_structure()

        res_labels, res_coords = [], []
        for model in self.structure:
            for chain in model:
                for res in chain:
                    hetflag, resseq, icode = res.get_id()

                    # 只保留蛋白残基 (排除 HETATM 和 HOH)
                    if hetflag == ' ' and res.has_id('CA'):
                        resname = res.get_resname()
                        if resname == "HOH":  # 排除水分子
                            continue

                        label = f"{chain.get_id()}:{resseq}{resname}"
                        res_labels.append(label)
                        res_coords.append(res['CA'].get_coord())
                        self.residue_info[label] = {
                            'resname': resname,
                            'chain': chain.get_id(),
                            'resseq': resseq
                        }

        res_coords = np.array(res_coords)
        if not self.ligand_network:
            self.build_ligand_network()

        lig_labels, lig_coords = [], []
        for atom_idx, data in self.ligand_network.nodes(data=True):
            symbol = data['symbol']
            coord = data['coord']
            label = f"{symbol}_{atom_idx}"
            lig_labels.append(label)
            lig_coords.append(coord)
        lig_coords = np.array(lig_coords)

        G = nx.Graph()
        for lbl, coord in zip(res_labels, res_coords):
            G.add_node(lbl, type='residue', coord=coord, **self.residue_info[lbl])
        for lbl, coord in zip(lig_labels, lig_coords):
            G.add_node(lbl, type='ligand', coord=coord)

        n_res = len(res_labels)
        for i in range(n_res):
            for j in range(i + 1, n_res):
                d = np.linalg.norm(res_coords[i] - res_coords[j])
                if d <= rr_cutoff:
                    G.add_edge(res_labels[i], res_labels[j],
                               type='residue-residue', distance=d)

        for i, r_lbl in enumerate(res_labels):
            for j, l_lbl in enumerate(lig_labels):
                d = np.linalg.norm(res_coords[i] - lig_coords[j])
                if d <= pl_cutoff:
                    G.add_edge(r_lbl, l_lbl,
                               type='residue-ligand', distance=d)

        self.complex_network = G
        return G