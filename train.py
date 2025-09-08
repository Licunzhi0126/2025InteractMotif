import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool,global_max_pool
import warnings
warnings.filterwarnings('ignore')

#=================================================================model============================================================#
def sample_motifs(edge_index,num_nodes,motif_size=3):
    adj_dict={i:[] for i in range(num_nodes)}
    for src,dst in edge_index.t().tolist():
        adj_dict[src].append(dst)
        adj_dict[dst].append(src)
    all_motifs=[[] for _ in range(num_nodes)]

    def extend(subgraph,ext,start_node):
        if len(subgraph)==motif_size:
            all_motifs[start_node].append(subgraph.copy())
            return
        for w in list(ext):
            if w in subgraph:
                continue
            new_subgraph=subgraph+[w]
            new_ext=set(ext) | set(adj_dict[w])
            new_ext-=set(new_subgraph)
            extend(new_subgraph,new_ext,start_node)

    for start_node in range(num_nodes):
        extend([start_node],set(adj_dict[start_node]),start_node)

    max_motifs=max(len(m) for m in all_motifs) if all_motifs else 1
    padded=[]
    for node_motifs in all_motifs:
        if len(node_motifs)==0:
            node_motifs=[[0]* motif_size]
        while len(node_motifs)<max_motifs:
            node_motifs.append(node_motifs[0])
        padded.append(node_motifs)
    return torch.tensor(padded,dtype=torch.long)

class SubstructureLSTMattention(nn.Module):
    def __init__(self,in_dim,hidden_dim,lstm_hidden):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=lstm_hidden,
            batch_first=True
        )
        self.W_p = nn.Linear(lstm_hidden, hidden_dim, bias=False)
        self.W_c = nn.Linear(in_dim, hidden_dim, bias=False)
        self.a = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self,h_center,h_paths):
        N,P,L,D=h_paths.size()
        h_paths = h_paths.float()
        h_paths_flat=h_paths.view(N*P,L,D)

        _,(h_last,_)=self.lstm(h_paths_flat)
        path_repr=h_last.squeeze(0).view(N,P,-1)

        h_c_expanded = h_center.unsqueeze(1).repeat(1, P, 1)
        scores = self.a(torch.tanh(self.W_p(path_repr) + self.W_c(h_c_expanded))).squeeze(-1)
        alpha = F.softmax(scores, dim=1)

        h_out=torch.sum(alpha.unsqueeze(-1) * path_repr,dim=1)
        return h_out,alpha

class StructureAwareGCN(nn.Module):
    def __init__(self,in_dim,hidden_dim,lstm_hidden,out_dim,motif_size=3):
        super().__init__()
        self.motif_size=motif_size
        self.sub_att = SubstructureLSTMattention(in_dim, hidden_dim, lstm_hidden)
        self.gcn1 = GCNConv(lstm_hidden, hidden_dim)
        self.gcn2 =GCNConv(hidden_dim,hidden_dim)
        self.dropout=nn.Dropout(0.3)
        self.fc_out=nn.Linear(hidden_dim*2,out_dim)

    def forward(self,x,edge_index,batch):
        N=x.size(0)

        motif_ids=sample_motifs(edge_index,N,motif_size=self.motif_size)
        h_motifs=x[motif_ids]

        h_sub,alpha=self.sub_att(x, h_motifs)
        h=F.relu(self.gcn1(h_sub,edge_index))
        h=self.dropout(h)
        h=F.relu(self.gcn2(h,edge_index))

        mean_pool = global_mean_pool(h, batch)
        max_pool = global_max_pool(h, batch)
        graph_out = torch.cat([mean_pool, max_pool], dim=-1)
        return self.fc_out(graph_out),alpha

#=========================================================DataLoader=====================================================================#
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
    feats, coords = [], []
    for _, attr in G.nodes(data=True):
        coords.append(attr["coord"])

        if attr["type"] == "residue":
            resname = attr.get("resname", "UNK")
            chain = attr.get("chain", "X")
            resseq = attr.get("resseq", 0)

            aa_feat = np.zeros(len(AMINO_ACIDS) + 1)
            aa_feat[AA_TO_IDX.get(resname, len(AMINO_ACIDS))] = 1

            chain_feat = [ord(chain[0]) / 90.0]
            resseq_feat = [resseq / 1000.0]
            type_feat = [1, 0]

            feat = np.concatenate([aa_feat, chain_feat, resseq_feat, type_feat])

        elif attr["type"] == "ligand":
            symbol = attr.get("symbol", "X")
            ele_feat = np.zeros(len(ELEMENTS) + 1)
            ele_feat[ELE_TO_IDX.get(symbol, len(ELEMENTS))] = 1
            type_feat = [0, 1]

            feat = np.concatenate([ele_feat, type_feat])

        else:
            feat = np.zeros(32)   # 占位，保持和 residue/ligand 统一长度

        feat = np.pad(feat, (0, 32 - len(feat)), 'constant')
        feats.append(feat)

    return np.array(feats, dtype=np.float32), np.array(coords, dtype=np.float32)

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

#==============================================build_network==============================================#
import os
import networkx as nx
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
import warnings

warnings.filterwarnings('ignore')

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
        mol=Chem.MolFromMol2File(self.ligand_mol2,sanitize=False)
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

#===========================================train_model=================================================#
epoch=100
learning_rate=0.01
batch_size=2


device =torch.device("cuda")
data_type='KD'# IC50,KI,KD
train_pdb_ids=[]
list1 =os.listdir('all_data/train/protein-ligand')
for i in list1:
    if '.ipynb_checkpoints' not in i:
        train_pdb_ids.append(i)

train_result=[]
train_pdb_ids_now=[]
for i in train_pdb_ids:
    with open(f'all_data/train/json/{i.upper()}.json','r') as file:
        data=json.load(file)
        data_type_cur=data["data"]["list"][0]['KDoriginal'].split('=')[0]
        if data_type_cur.upper() != data_type:
            continue
        pkd_values=[item['pkd'] for item in data["data"]["list"]][0]
        train_result.append(pkd_values)
        train_pdb_ids_now.append(i)

test_pdb_ids=[]
list1=os.listdir('all_data/test/protein-ligand')
for i in list1:
    if '.ipynb_checkpoints' not in i:
        test_pdb_ids.append(i)

test_result=[]
test_pdb_ids_now=[]
for i in test_pdb_ids:
    with open(f'all_data/test/json/{i.upper()}.json','r') as file:
        data=json.load(file)
        data_type_cur=data["data"]["list"][0]['KDoriginal'].split('=')[0]
        if data_type_cur.upper() != data_type:
            continue
        pkd_values=[item['pkd'] for item in data["data"]["list"]][0]
        test_result.append(pkd_values)
        test_pdb_ids_now.append(i)

base_train_dir="all_data/train/protein-ligand"
base_test_dir="all_data/test/protein-ligand"

print(len(test_result))
print(len(test_pdb_ids_now))
print(len(train_result))
print(len(train_pdb_ids_now))

train_dataset=BiomolecularDataset(
    base_dir=base_train_dir,
    pdb_ids=train_pdb_ids_now,
    labels=train_result,
    builder_cls=BiomolecularNetwork,
    rr_cutoff=8.0,
    pl_cutoff=4.0
)

test_dataset=BiomolecularDataset(
    base_dir=base_test_dir,
    pdb_ids=test_pdb_ids_now,
    labels=test_result,
    builder_cls=BiomolecularNetwork,
    rr_cutoff=8.0,
    pl_cutoff=4.0
)



from torch_geometric.loader import DataLoader  # ⚠️ 用 torch_geometric 的 DataLoader
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# 数据加载
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

# 模型初始化
sample_data = train_dataset[0]
in_dim = sample_data.x.shape[1]

model = StructureAwareGCN(
    in_dim=in_dim,
    hidden_dim=64,
    lstm_hidden=32,
    out_dim=1,
    motif_size=3
).to(device)

import torch.optim as optim
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
criterion = nn.MSELoss()

best_val_rmse = float('inf')

# ================= Training Loop =================
for epoch_idx in range(epoch):
    model.train()
    total_loss = 0
    for batch in train_loader:
        batch = batch.to(device)
        out, _ = model(batch.x, batch.edge_index,batch.batch)
        # 标签需要是 float
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(out.squeeze(), batch.y.float())
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    # ================= Validation =================
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            out, _ = model(batch.x, batch.edge_index,batch.batch)
            loss = criterion(out.squeeze(), batch.y.float())
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)
    val_rmse = avg_val_loss ** 0.5

    print(f"Epoch {epoch_idx+1}/{epoch} | Train Loss: {avg_loss:.4f} | Val RMSE: {val_rmse:.4f}")

    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        torch.save(model.state_dict(), f"best_model_{data_type}.pth")
    torch.cuda.empty_cache()