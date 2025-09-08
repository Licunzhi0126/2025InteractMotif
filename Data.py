import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
import numpy as np

AMINO_ACIDS = [
    "ALA","ARG","ASN","ASP","CYS",
    "GLN","GLU","GLY","HIS","ILE",
    "LEU","LYS","MET","PHE","PRO",
    "SER","THR","TRP","TYR","VAL"
]

AA_TO_IDX={aa:i for i ,aa in enumerate(AMINO_ACIDS)}

ELEMENTS = ["C","N","O","S","P","F","Cl","Br","I"]
ELE_TO_IDX = {e:i for i,e in enumerate(ELEMENTS)}

EDGE_TYPES = ["residue-residue","residue-ligand","bond"]
EDGE_TO_IDX = {t:i for i,t in enumerate(EDGE_TYPES)}

def get_node_features(G):
    feats,coords=[],[]
    for _,attr in G.nodes(data=True):
        coords.append(attr["coord"])

        if attr["type"]=="residue":
            resname=attr.get("resname","UNK")
            chain=attr.get("chain","X")
            resseq=attr.get("resseq",0)

            aa_feat=np.zeros(len(AMINO_ACIDS)+1)
            aa_feat[AA_TO_IDX.get(resname,len(AMINO_ACIDS))] = 1

            chain_feat=[ord(chain[0])/90.0]
            resseq_feat=[resseq/1000.0]
            type_feat=[1,0]

            feat = np.concatenate([aa_feat, chain_feat, resseq_feat, type_feat])

        elif attr["type"]=="ligand":
            symbol=attr.get("symbol","X")
            ele_feat=np.zeros(len(ELEMENTS)+1)
            ele_feat[ELE_TO_IDX.get(symbol, len(ELEMENTS))] = 1
            type_feat = [0, 1]

            feat=np.concatenate([ele_feat,type_feat])

        else:
            feat=np.zeros(5)
        feats.append(feat)

    return np.array(feats,dtype=float),np.array(coords,dtype=float)

def get_edge(G):
    edges,edge_attr=[],[]
    for u,v,attr in G.edges(data=True):
        edges.append([list(G.nodes).index(u),list(G.nodes).index(v)])

        edge_type=attr.get("type","residue-residue")
        et_feat=np.zeros(len(EDGE_TYPES))
        et_feat[EDGE_TO_IDX.get(edge_type, 0)] = 1

        dist_feat=[attr.get("distance",0.0)]
        edge_feat=np.concatenate([et_feat,dist_feat])

        edge_attr.append(edge_feat)

    if len(edges)==0:
        return torch.empty((2,0),dtype=torch.long),torch.empty((0,len(EDGE_TYPES)+1),dtype=torch.float)

    edge_index=torch.tensor(np.array(edges).T,dtype=torch.long)
    edge_attr=torch.tensor(np.array(edge_attr),dtype=torch.float)

    return edge_index,edge_attr

class BiomolecularDataset(Dataset):
    def __init__(self, base_dir, pdb_ids, labels, builder_cls, rr_cutoff=8.0, pl_cutoff=4.0):
        self.base_dir=base_dir
        self.pdb_ids=pdb_ids
        self.labels=labels
        self.builder_cls=builder_cls
        self.rr_cutoff=rr_cutoff
        self.pl_cutoff=pl_cutoff

    def __len__(self):
        return len(self.pdb_ids)

    def __getitem__(self, idx):
        pdb_id=self.pdb_ids[idx]
        y=self.labels[idx]
        builder=self.builder_cls(self.base_dir,pdb_id)
        G = builder.build_complex_network(rr_cutoff=self.rr_cutoff, pl_cutoff=self.pl_cutoff)
        x,pos=get_node_features(G)
        edge_index,edge_attr=get_edge(G)

        return Data(x=torch.tensor(x),dtype=torch.float,
                    pos = torch.tensor(pos, dtype=torch.float),
                    edge_index = edge_index,
                    edge_attr = edge_attr,
                    y = torch.tensor(y, dtype=torch.long)
        )

