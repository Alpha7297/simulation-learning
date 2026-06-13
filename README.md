# simulation-learning

This repository keeps the Simulation course projects in separate branches.

## Branches

| branch | topic |
| --- | --- |
| `rigidbody` | rigid body simulation |
| `liquid` | FLIP/SPH liquid simulation |
| `FEM` | FEM elastomer simulation |
| `MPM` | MPM elastomer simulation |
| `liquid_simulation` | FLIP/PIC/APIC experiment |

## Environment

The shared Conda environment is defined in [`environments.yml`](environments.yml).

Version sources checked from the branches:

- `python=3.11.15`
- `taichi==1.7.4`
- `numpy==2.3.1`
- `scipy`

Create the environment:

```powershell
conda env create -f environments.yml
conda activate taichi-learning
```

## Usage

Check out the branch you need,then run its scripts.

```powershell
git checkout rigidbody
python check_version.py
```

```powershell
git checkout liquid
python FLIP.py
python SPH.py
```

```sh
git checkout FEM
make explicit
make implicit
make experiment
```

```powershell
git checkout MPM
python simulate.py
```

```powershell
git checkout liquid_simulation
```