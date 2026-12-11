import numpy as np
import matplotlib.pyplot as plt
import f90nml

plt.rc('xtick', labelsize = 14)
plt.rc('ytick', labelsize = 14)
plt.rc('axes', labelsize = 16)
plt.rc('axes', titlesize = 20)
plt.rc('figure', titlesize = 20)
plt.rc('legend', fontsize = 14)
plt.rcParams['lines.linewidth'] = 2

import os, sys
abspath = os.path.abspath(__file__);dname = os.path.dirname(abspath);os.chdir(dname)
currentdir = os.path.dirname(os.path.realpath(__file__));parentdir = os.path.dirname(currentdir);sys.path.append(parentdir)

import helperFunctions as helper
import getTargetInfo
targetDir = getTargetInfo.getTargetDir()

inFilePath = f'{targetDir}/aorsa2d.in'
nml = f90nml.read(inFilePath)

fieldsDict = helper.getFieldsDictionary(vtkFileName= 'Efield_2D.vtk')

rs = fieldsDict['R']
zs = fieldsDict['Z']
Eplus = fieldsDict['mod_eplus']
Eminus = fieldsDict['mod_eminus']
Epara = fieldsDict['mod_eb']

rs = np.concatenate((-rs[::-1], rs))
Eplus = np.concatenate((Eplus[::-1, :], Eplus), axis=0)
Eminus = np.concatenate((Eminus[::-1, :], Eminus), axis=0)
Epara = np.concatenate((Epara[::-1, :], Epara), axis=0)

fig,ax = plt.subplots(figsize = (10,4))

vlim = 2000
pcm = plt.pcolormesh(zs, rs, Eplus, shading="auto", cmap = 'bwr', vmin = 0, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=r"|E$_{+}$|",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')

shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()

plt.savefig(f'{targetDir}/EplusMAG_{shotDirectory}.jpg', dpi=300)



fig,ax = plt.subplots(figsize = (10,4))

vlim = 2000
pcm = plt.pcolormesh(zs, rs, Eminus, shading="auto", cmap = 'bwr', vmin = 0, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=r"|E$_{-}$|",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')

shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()

plt.savefig(f'{targetDir}/EminusMAG_{shotDirectory}.jpg', dpi=300)



fig,ax = plt.subplots(figsize = (10,4))

vlim = 50
pcm = plt.pcolormesh(zs, rs, Epara, shading="auto", cmap = 'bwr', vmin = 0, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=r"|E$_{||}$|",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')

shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()

plt.savefig(f'{targetDir}/EparaMAG_{shotDirectory}.jpg', dpi=300)