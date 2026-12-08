import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import json
from pathlib import Path
from SVMhard2 import SVMhard2

# Project 4
# Python rewrite (SRM) - note: much slower than matlab version due to slow numpy matrix inversion

parser = argparse.ArgumentParser(description="Run the supplied SVM data or a seed/rho experiment.")
parser.add_argument('--seed', type=int, help='Generate experiment data with this NumPy seed.')
parser.add_argument('--rho', type=float, help='ADMM parameter (default: 10).')
args = parser.parse_args()
if args.seed is not None and not 0 <= args.seed < 2**32:
    parser.error('--seed must be between 0 and 2**32 - 1')
rho = 10 if args.rho is None else args.rho
if not np.isfinite(rho) or rho <= 0:
    parser.error('--rho must be finite and positive')

base_dir = Path(__file__).resolve().parent
experiment = args.seed is not None or args.rho is not None
if experiment:
    # Allocate a fresh index even when repeating the same seed and rho.
    run_index = 1
    while True:
        output_dir = base_dir / f'test_output_{run_index}'
        try:
            output_dir.mkdir()
            break
        except FileExistsError:
            run_index += 1
else:
    output_dir = base_dir / 'output'
    output_dir.mkdir(exist_ok=True)

for subdir in ('autograde', 'images', 'report', 'code'):
    (output_dir / subdir).mkdir(exist_ok=True)
with (output_dir / 'settings.json').open('w') as outfile:
    json.dump({'seed': args.seed, 'rho': rho,
               'data_source': 'numpy' if args.seed is not None else 'matlab.dat'},
              outfile, indent=2)
print(f'Output folder: {output_dir}')
print(f'Seed: {args.seed}, rho: {rho}')

def write_b(out: str, b: np.ndarray):
    with open(out, "w") as outfile:
        outfile.writelines(["b\n"])
        outfile.writelines([f"{b[i]}\n" for i in range(len(b))])

def read_dat(file: str, u_list: list[np.ndarray], v_list: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    with open(file, "r") as infile:
        lines = infile.readlines()
        for i in range(3):
            u1 = np.array([float(x) for x in lines[4*i].split()])
            u2 = np.array([float(x) for x in lines[4*i+1].split()])
            v1 = np.array([float(x) for x in lines[4*i+2].split()])
            v2 = np.array([float(x) for x in lines[4*i+3].split()])
            u_list[i+1] = np.block([[u1], [u2]])
            v_list[i+1] = np.block([[v1], [v2]])
        
    return u_list, v_list

v: list[np.ndarray] = [np.zeros(0) for _ in range(4)]
u: list[np.ndarray] = [np.zeros(0) for _ in range(4)]

v[0] = np.array([[1, 2, 3, 1, 1, 3, -1, -3],
                 [-1, 0, -2, -0.5, -4, -3, -3,-3]])
u[0] = np.array([[-1, -1, 0, 1, -3, -4, 0.5, 3, 0.5], 
                 [0, 1, 2, 3, 0, -2, 2, 2.5, 2.5]])

# With no seed, use the exact supplied data required by the autograder.
# Passing only --rho also uses these data, but writes to a test folder.
matlab_random = args.seed is None
if matlab_random:
    u, v = read_dat(base_dir / "matlab.dat", u, v)
else:
    np.random.seed(args.seed)
    u[1] = 10.1*np.random.randn(2,20)+15
    v[1] = -10.1*np.random.randn(2,20)-15
    u[2] = 10.1*np.random.randn(2,20)+10
    v[2] = -10.1*np.random.randn(2,20)-10
    u[3] = 10.1*np.random.randn(2,50)+18
    v[3] = -10.1*np.random.randn(2,50)-18

# Autograded part
for i in range(len(u)):
    print(f'Dataset {i+1}')
    lamb, mu, w, b = SVMhard2(rho, u[i], v[i])
    # For autograder
    fname = os.path.join(output_dir, 'autograde', f'b{i+1}.txt')
    try:
        len(b)
        write_b(fname, b)
    except:
        write_b(fname, np.array([b]))
    
    try:
        imname = os.path.join(output_dir, 'images', f'img{i+1}.png')
        plt.pause(0.5)
        plt.savefig(imname)
        plt.close('all')
    except:
        pass
