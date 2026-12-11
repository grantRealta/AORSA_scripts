import numpy as np
import matplotlib.pyplot as plt
import f90nml

plt.rc('xtick', labelsize = 14)
plt.rc('ytick', labelsize = 14)
plt.rc('axes', labelsize = 16)
plt.rc('axes', titlesize = 16)
plt.rc('figure', titlesize = 20)
plt.rc('legend', fontsize = 14)
plt.rcParams['lines.linewidth'] = 2

import os, sys
abspath = os.path.abspath(__file__);dname = os.path.dirname(abspath);os.chdir(dname)
currentdir = os.path.dirname(os.path.realpath(__file__));parentdir = os.path.dirname(currentdir);sys.path.append(parentdir)

import helperFunctions as helper
import getTargetInfo
targetDir = getTargetInfo.getTargetDir()

eps_0 = 8.854e-12
c = 2.998e8

nml = f90nml.read(f'{targetDir}/aorsa2d.in')
BfieldsDict = helper.getFieldsDictionary(vtkFileName='Bfield_2D.vtk')
EfieldsDict = helper.getFieldsDictionary(vtkFileName='Efield_2D.vtk')

rs = BfieldsDict['R']
zs = BfieldsDict['Z']

Bx = BfieldsDict['Bx']
By = BfieldsDict['By']
Bz = BfieldsDict['Bz']

B_mag = np.sqrt(Bx**2 + By**2 + Bz**2)
print(f'max B: {np.nanmax(B_mag)}')
omega = nml['aorsa2din']['freqcy']*2*np.pi

print(f'f: {nml['aorsa2din']['freqcy']/1e6} MHz')

xn = EfieldsDict['xn']*1e19
densityProfDict = helper.getDensityProfiles()

speciesInfoDict = helper.getSpeciesInfo()
w_cs = []
w_p2s = []

for i, name in enumerate(speciesInfoDict['names']):
    q = speciesInfoDict['qs'][i]
    m = speciesInfoDict['ms'][i]
    w_cs.append(q*B_mag/m)

    denFrac = densityProfDict[name][0]/densityProfDict['e'][0]

    density2D = xn*(denFrac)
    print(f'density fraction: {denFrac}')
    print(f'max density: {np.nanmax(density2D)}')

    w_p2s.append(q**2*density2D/(m*eps_0))

w_p2s = np.array(w_p2s)
w_cs = np.array(w_cs)

R = 1 - np.sum(w_p2s/(omega*(omega+w_cs)),axis = 0)

max_kpara = np.sqrt(R)*omega/c

rs = np.concatenate((-rs[::-1], rs))
max_kpara = np.concatenate((max_kpara[::-1, :], max_kpara), axis=0)
B_mag = np.concatenate((B_mag[::-1, :], B_mag), axis=0)

vlim = np.nanmax(np.abs(max_kpara))

fig,ax = plt.subplots(figsize = (10,4))

#max_kpara[max_kpara < 10] = np.nan

pcm = plt.pcolormesh(zs, rs, max_kpara, shading="auto", cmap = 'plasma')
cb = fig.colorbar(pcm, ax=ax, label=r"max $k_{||} = \omega R /c$  (1/m)",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')


shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()


plt.savefig(f'{targetDir}/maxKpara_{shotDirectory}.jpg', dpi=300)
plt.show()