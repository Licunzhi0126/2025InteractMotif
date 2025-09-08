import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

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
        self.gcn = GCNConv(lstm_hidden, out_dim)

    def forward(self,x,edge_index):
        N=x.size(0)

        motif_ids=sample_motifs(edge_index,N,motif_size=self.motif_size)
        h_motifs=x[motif_ids]

        h_sub,alpha=self.sub_att(x, h_motifs)
        out=self.gcn(h_sub,edge_index)
        return out,alpha

