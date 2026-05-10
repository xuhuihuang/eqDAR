import argparse
import yaml
import os

parser = argparse.ArgumentParser()
parser.add_argument("--pdb_file", type=str, default="./fixed.pdb", help="Path to the PDB file")
parser.add_argument("--input_dir", type=str, default="./traj_dt1ns", help="Input directory containing trajectory files")
parser.add_argument("--output_dir", type=str, default="./graph", help="Output directory for processed data")
parser.add_argument("--cutoff", type=float, default=0.5, help="Cutoff distance in nm")
parser.add_argument("--cg_degree", type=int, default=1, help="Coarse-graining degree")
parser.add_argument("--chain", action="append", default=[], help="Per-chain override as CHAIN_ID[:selection[:cg_degree[:cutoff]]], for example A:CA:1:0.5")
parser.add_argument("--yaml_file", type=str, default="./dataprocess.yaml", help="Path for the generated YAML file")
args = parser.parse_args()

chains = {}
for chain in args.chain:
    fields = chain.split(":")
    chain_config = {}
    if len(fields) >= 2 and fields[1]:
        chain_config["selection"] = fields[1]
    if len(fields) >= 3 and fields[2]:
        chain_config["cg_degree"] = int(fields[2])
    if len(fields) == 4 and fields[3]:
        chain_config["cutoff"] = float(fields[3])

    if len(fields) <= 4 and fields[0]:
        chains[fields[0]] = chain_config

config = {
    "paths": {
        "pdb_file": args.pdb_file,
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
    },
    "defaults": {
        "cutoff": args.cutoff,
        "cg_degree": args.cg_degree,
        "selection": "auto",
    },
    "chains": chains,
}

yaml_dir = os.path.dirname(args.yaml_file)
if yaml_dir:
    os.makedirs(yaml_dir, exist_ok=True)

with open(args.yaml_file, "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

print(f"Wrote YAML config to {args.yaml_file}")
