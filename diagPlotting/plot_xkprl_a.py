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
xkprl_a = fieldsDict['xkprl_a']

rs = np.concatenate((-rs[::-1], rs))
xkprl_a = np.concatenate((xkprl_a[::-1, :], xkprl_a), axis=0)

fig,ax = plt.subplots(figsize = (10,4))

vlim = np.nanmax(xkprl_a)
pcm = plt.pcolormesh(zs, rs, xkprl_a, shading="auto", cmap = 'bwr', vmin = -vlim, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=r"xkprl_a",shrink = 0.7)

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

saveDirectory = '/global/homes/g/grutherf/codes/AORSA_scripts/plotHolder/Eplus'
#plt.savefig(f'{saveDirectory}/Eplus_{shotDirectory}.jpg', dpi=300)

plt.show()