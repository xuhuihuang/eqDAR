import numpy as np
import torch
from torch_geometric.data import Data
import mdtraj as md
import pickle, glob, os
import yaml
from tqdm import tqdm   
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

import argparse
parser = argparse.ArgumentParser()
default_yaml_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataprocess_example.yaml")
parser.add_argument("--yaml_file", type=str, default=default_yaml_file, help="Path to the YAML config file")
args = parser.parse_args()

try:
    with open(args.yaml_file) as f:
        config = yaml.safe_load(f) or {}
except FileNotFoundError:
    parser.error(f"YAML config file not found: {args.yaml_file}")
except yaml.YAMLError as exc:
    parser.error(f"Invalid YAML in config file '{args.yaml_file}': {exc}")

if not isinstance(config, dict):
    parser.error(
        f"Invalid YAML config in '{args.yaml_file}': top-level document must be a mapping/object."
    )

paths = config.get("paths", {}) or {}
defaults = config.get("defaults", {}) or {}
chains = config.get("chains", {}) or {}

pdb_file = paths.get("pdb_file", "./fixed.pdb")
cutoff = defaults.get("cutoff", 0.5)  # nm
cg_degree = defaults.get("cg_degree", 1)
selection = defaults.get("selection", "auto")
input_dir = paths.get("input_dir", "./traj_dt1ns")
output_dir = paths.get("output_dir", "./graph")
os.makedirs(output_dir, exist_ok=True)

def get_chain_config(chain):
    return chains.get(chain, {}) or {}

def get_chain_value(chain, key, default):
    return get_chain_config(chain).get(key, default)

def get_chain_cutoff(chain):
    return float(get_chain_value(chain, "cutoff", cutoff))

def average_position(positions, box):
    box_inv = np.linalg.inv(box)
    frac = positions @ box_inv.T  # shape (N, 3)
    frac0 = frac[0]
    delta = frac - frac0
    delta -= np.round(delta)  
    frac_unwrapped = frac0 + delta
    center_frac = frac_unwrapped.mean(axis=0)
    center_cart = center_frac @ box.T
    return center_cart

def find_cg_pos(ca_pos,cg_degree,box,dic_chain,node_chain):
    """
    Calculate coarse-grained positions and indices.
    Accepts/returns cartesian coordinates while operates on reciprocal space .
    """
    cg_pos = []
    cg_index = []
    cg_chain = []
    cg_cutoff = []
    count = 0
    for i in dic_chain.keys():
        chain_cg_degree = int(get_chain_value(i, "cg_degree", cg_degree))
        chain_cutoff = get_chain_cutoff(i)
        chain_mask = np.where(node_chain == dic_chain[i])[0]
        chain_pos = ca_pos[chain_mask]
        for j in range(len(chain_pos)//chain_cg_degree+int(len(chain_pos)%chain_cg_degree !=0)):
            window = chain_pos[j*chain_cg_degree:(j+1)*chain_cg_degree]
            cg_index.extend([count]*len(window))
            cg_chain.append(dic_chain[i])
            cg_cutoff.append(chain_cutoff)
            count += 1
            if len(window) == 1:
                cg_pos.append(window[0])
            else:
                cg_pos.append(average_position(window,box))
    return np.array(cg_pos), np.array(cg_index), np.array(cg_chain), np.array(cg_cutoff)

def periodic_boundary(diff, box):
    box_inv = torch.linalg.inv(box)
    diff_frac =  torch.einsum('ij,nmj->nmi', box_inv, diff)
    diff_frac -= torch.round(diff_frac)
    diff = torch.einsum('ij,nmj->nmi', box, diff_frac)
    return diff 

def find_neighbors(pos, box, cutoff, max_num_neighbors=20, loop=True, direction="source_to_target"):
    N = pos.size(0)
    diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # [N, N, 3]
    diff = periodic_boundary(diff, box)
    dist2 = (diff ** 2).sum(dim=-1)  # [N, N]
    if isinstance(cutoff, torch.Tensor):
        cutoff = torch.maximum(cutoff.unsqueeze(0), cutoff.unsqueeze(1))
    mask = (dist2 < cutoff ** 2)
    if not loop:
        mask &= ~torch.eye(N, dtype=torch.bool, device=pos.device)

    edge_index_list = []
    edge_weight_list = []
    diff_list = []

    for i in range(N):
        valid = mask[i]  # [N]
        d2 = dist2[i][valid]  # distances to neighbors
        j_indices = valid.nonzero(as_tuple=False).squeeze(1)  # neighbor indices

        if d2.numel() > max_num_neighbors:
            topk = torch.topk(d2, max_num_neighbors, largest=False)
            j_indices = j_indices[topk.indices]
            d2 = d2[topk.indices]

        i_indices = torch.full_like(j_indices, i)

        edge_index_list.append(torch.stack([i_indices, j_indices], dim=0))
        edge_weight_list.append(d2.sqrt())
        diff_list.append(diff[i, j_indices])

    edge_index = torch.cat(edge_index_list, dim=1)  # [2, E]
    edge_weight = torch.cat(edge_weight_list)       # [E]
    displacement = torch.cat(diff_list, dim=0)      # [E, 3]

    if direction == "source_to_target":
        pass  
    elif direction == "target_to_source":
        edge_index = edge_index[[1, 0]]
        displacement = -displacement
    else:
        raise ValueError("Invalid direction")

    return edge_index, edge_weight, displacement

# node embedding distinguishing chains 
print("Reading and processing PDB file...")
z_str = []
ele_str = []
red_str = []
chain_str = []
with open(pdb_file) as f:
    for line in f:
        if line.startswith("ATOM") or line.startswith("HETATM"):
            atom_name = line[12:17].strip()
            ele_name = line[77:78].strip()
            red_name = line[17:20].strip()
            chain_name = line[21:22].strip()
            red_str.append(red_name)
            z_str.append(atom_name)
            ele_str.append(ele_name)
            chain_str.append(chain_name)

dic_atom = {e:i for i, e in enumerate(np.unique(z_str))}
z_num = np.array([dic_atom[name] for name in z_str])
dic_red = {e:i for i, e in enumerate(np.unique(red_str))}
red_num = np.array([dic_red[name] for name in red_str])
dic_ele = {e:i for i, e in enumerate(np.unique(ele_str))}
ele_num = np.array([dic_ele[name] for name in ele_str])
dic_chain = {e:i for i,e in enumerate(np.unique(chain_str))}
chain_num = np.array([dic_chain[name] for name in chain_str])

pro_red = np.array(['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS',
                    'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP',
                    'TYR', 'VAL'])
pro_red_num = np.array([dic_red[name] for name in pro_red if name in dic_red.keys()])

all_chain = []
for chain in dic_chain.keys():
    chain_id = dic_chain[chain]
    chain_mask = (chain_num == chain_id) # atomic
    chain_red = red_num[chain_mask] # atomic
    chain_selection = get_chain_value(chain, "selection", selection)
    if isinstance(chain_selection, str):
        chain_selection = chain_selection.lower()
    if chain_selection == "heavy" or (chain_selection == "auto" and not np.any(np.isin(np.unique(chain_red), pro_red_num))): # permits nonstandard residues
        chain_mask &= (ele_num != dic_ele['H'])  # heavy atom
        chain_emb = ele_num[chain_mask]
        mode = 'heavy'
    else:
        chain_mask &= (z_num == dic_atom['CA'])  # CA atom
        chain_emb = red_num[chain_mask]
        mode = 'CA'
    print(f"chain: {chain}, num_atoms: {len(chain_emb)}")
    # differenate chains
    all_chain.append({
        'chain id': chain_id,
        'selection mode': mode,
        'chain embed': chain_emb,
        'chain selection mask': chain_mask
    })

with open(os.path.join(output_dir, 'all_chain_nodes.pickle'),'wb') as f:
    pickle.dump(all_chain,f)

node_embed = []
node_mask = np.zeros(len(z_num), dtype=bool)
for chain in all_chain:
    if len(node_embed) > 0:
        node_embed.extend(chain['chain embed']+np.max(node_embed)+1)
    else:
        node_embed.extend(chain['chain embed'])
    node_mask += chain['chain selection mask']
node_embed = np.array(node_embed)
node_mask = np.array(node_mask)
node_chain = chain_num[node_mask]

# construct molecular graph
print("Generating molecular graphs...")
files = list(glob.glob(os.path.join(input_dir, "*.xtc")))+list(glob.glob(os.path.join(input_dir, "*.dcd")))

for i,file in tqdm(enumerate(files)):
    traj = md.load(file,top=pdb_file)
    traj_data = []
    pos = traj.xyz
    for xyz in pos:
        sele_pos = xyz[node_mask]
        cg_pos, cg_index, cg_chain, cg_cutoff = find_cg_pos(sele_pos,cg_degree,box=traj.unitcell_vectors[0],dic_chain=dic_chain,node_chain=node_chain)
        edge_index, edge_weight, edge_vec = find_neighbors(torch.tensor(cg_pos),torch.tensor(traj.unitcell_vectors[0]), torch.tensor(cg_cutoff))
        traj_data.append(Data(z=torch.tensor(node_embed),
                              pos=torch.tensor(cg_pos),
                              cg_index = torch.tensor(cg_index),
                              cg_chain = torch.tensor(cg_chain),
                              cg_cutoff = torch.tensor(cg_cutoff),
                              edge_index = edge_index,
                              edge_weight = edge_weight,
                              edge_vec = edge_vec
                              ))
    with open(os.path.join(output_dir, 'traj_%i.pickle'%i),'wb') as f:
        pickle.dump(traj_data,f)
