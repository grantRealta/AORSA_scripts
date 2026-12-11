import numpy as np
import os, sys
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

#these shenanigans relate to vscode not having the working directory as the directory of the file it runs
abspath = os.path.abspath(__file__)
dname = os.path.dirname(abspath)
os.chdir(dname)
currentdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(currentdir)
sys.path.append(parentdir)
import setupInputFiles
import getGfileDict


rhos = np.linspace(0.0, 1.0, 101)

n_0 = 1.57e19; n_1 = 5e18; r_1 = 3.2; r_2 = .4
n_e = (n_0-n_1)*(1-rhos**r_1)**r_2+n_1

n_e = np.array([float(f"{x:.3g}") for x in n_e])

T_e0 = 28; T_e1 = .1; t_1 = 3.2; t_2 = .4
T_e = (T_e0-T_e1)*(1-rhos**t_1)**t_2+T_e1

T_i0 = 20; T_i1 = .1; t_1 = 3.2; t_2 = .4
T_i = (T_i0-T_i1)*(1-rhos**t_1)**t_2+T_i1

X_H = 0.1

n_D = (1-X_H)*n_e
n_H = X_H*n_e

T_e = np.array([float(f"{x:.3g}") for x in T_e])
T_i = np.array([float(f"{x:.3g}") for x in T_i])


fs_MHz = [20, 25, 30, 35, 40]#,20,25,30]

nmodesx = 32
nmodesy = 128

nproc = 16


S_RHO_N_GRID = np.round(np.concatenate([
    rhos,
    np.zeros(181-len(rhos))
]),3)

S_RHO_T_GRID = np.round(np.concatenate([
    rhos,
    np.zeros(181-len(rhos))
]),3)

S_Ne_S = np.concatenate([
    n_e,
    np.zeros(181-len(rhos))
])
S_ND_S = np.concatenate([
    n_D,
    np.zeros(181-len(rhos))
])
S_NH_S = np.concatenate([
    n_H,
    np.zeros(181-len(rhos))
])
S_N_S = np.concatenate([
    S_Ne_S,
    S_ND_S,
    S_NH_S,
])

S_N_S = np.concatenate([
    S_N_S,
    np.zeros(1087-len(S_N_S))

])

S_Te_S = np.concatenate([
    T_e,
    np.zeros(181-len(rhos))
])
S_TD_S = np.concatenate([
    T_i,
    np.zeros(181-len(rhos))
])
S_TH_S = np.concatenate([
    T_i,
    np.zeros(181-len(rhos))
])
S_T_S = np.concatenate([
    S_Te_S,
    S_TD_S,
    S_TH_S,
])

S_T_S = np.concatenate([
    S_T_S,
    np.zeros(1087-len(S_T_S))

])

S_ZEFF = np.concatenate([
    np.ones(len(rhos)),
    np.zeros(181-len(rhos))
])

aorsaEdits = {
    'aorsa2din':{
    'nmodesx' : nmodesx,
    'nmodesy' : nmodesy,
    'nprow' : int(nproc**.5),
    'npcol' : int(nproc**.5),
    'nzeta_wdote' : 0,
    'nzeta_wdoti' : 0,
    },
    'STATE':{
        'S_NRHO_N': len(rhos),
        'S_RHO_N_GRID' : S_RHO_N_GRID,
        'S_RHO_T_GRID' : S_RHO_T_GRID,
        'S_ZEFF' : S_ZEFF,
        'S_N_S' : S_N_S,
        'S_T_S' : S_T_S,
    }
}

targetStem = f'/global/homes/g/grutherf/codes/AORSA_scripts/aorsa_batch/Hammir_shots/Hammir_zeroBeta/updatedMulti'

for f in fs_MHz:

    targetDir = f'{targetStem}/Hammir_zeroBeta_{np.max(n_e)/1e19:.1f}ne_{X_H}XH_{np.max(T_i):.1f}Ti_{np.max(T_e):.1f}Te_{f}MHz_{nmodesx}x{nmodesy}_TEST'

    aorsaEdits['aorsa2din']['freqcy'] = f*1e6

    inputFileHelper = setupInputFiles.InputFileHelper(targetDir = targetDir, 
                                                aorsa_edits=aorsaEdits,
                                                )
    inputFileHelper.copyInputFileTemplates()
    inputFileHelper.setupAORSA()
    os.system(f'cd "{targetDir}" && bash runAORSA.sh "{targetDir}"')
    #"""