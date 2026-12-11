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

fieldsDict = helper.getFieldsDictionary(vtkFileName= 'Poynting_2D.vtk')

rs = fieldsDict['R']
zs = fieldsDict['Z']
Spx = fieldsDict['Spx']
Spy = fieldsDict['Spy']
Spz = fieldsDict['Spz']

rs = np.concatenate((-rs[::-1], rs))
Spx = np.concatenate((Spx[::-1, :], Spx), axis=0)
Spy = np.concatenate((Spy[::-1, :], Spy), axis=0)
Spz = np.concatenate((Spz[::-1, :], Spz), axis=0)

fig,ax = plt.subplots(figsize = (10,4))

vlim = .04#np.nanmax(Spx)
pcm = plt.pcolormesh(zs, rs, Spx, shading="auto", cmap = 'bwr', vmin = 0, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=r"Spx",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])
helper.addWall(ax)
ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')

shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()

plt.savefig(f'{targetDir}/Spx_{shotDirectory}.jpg', dpi=300)


fig,ax = plt.subplots(figsize = (10,4))

vlim = .25
pcm = plt.pcolormesh(zs, rs, Spy, shading="auto", cmap = 'bwr', vmin = 0, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=r"Spy",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])
helper.addWall(ax)

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')

shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()

plt.savefig(f'{targetDir}/Spy_{shotDirectory}.jpg', dpi=300)



fig,ax = plt.subplots(figsize = (10,4))

vlim = .25
pcm = plt.pcolormesh(zs, rs, Spz, shading="auto", cmap = 'bwr', vmin = 0, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=r"Spz",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])
helper.addWall(ax)

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')

shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()

plt.savefig(f'{targetDir}/Spz_{shotDirectory}.jpg', dpi=300)