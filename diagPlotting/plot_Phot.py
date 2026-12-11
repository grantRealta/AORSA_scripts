import numpy as np
import matplotlib.pyplot as plt
import f90nml

import numpy as np
from scipy.special import wofz
Z = lambda z: 1j*np.sqrt(np.pi)*wofz(z)      # plasma dispersion function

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

def P_e(kpar, Te_keV, ne, f, nu_over_w=0.0):
    e, me, eps0 = 1.602e-19, 9.109e-31, 8.854e-12
    w   = 2*np.pi*f
    vte = np.sqrt(2*Te_keV*1e3*e/me)
    lD2 = eps0*Te_keV*1e3/(ne*e)
    zeta = w*(1+1j*nu_over_w)/(np.abs(kpar)*vte)
    return 1 + (1 + zeta*Z(zeta))/(kpar**2*lD2)


fieldsDict = helper.getFieldsDictionary(vtkFileName= 'Efield_2D.vtk')

n_e = fieldsDict['xn']*1e19 #peaks at 1.57e19
T_e = fieldsDict['xkte']/1e3 #peaks at 20 keV


rs = fieldsDict['R']
zs = fieldsDict['Z']

rs = np.concatenate((-rs[::-1], rs))
n_e = np.concatenate((n_e[::-1, :], n_e), axis=0)
T_e = np.concatenate((T_e[::-1, :], T_e), axis=0)


kpara = 1.5

Ps = P_e(kpara, T_e, n_e, 20e6)

fig,ax = plt.subplots(figsize = (10,4))

toPlot = np.real(Ps)

vlim = np.nanmax(toPlot)
pcm = plt.pcolormesh(zs, rs, toPlot, shading="auto", cmap = 'bwr', vmin = -vlim, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label=f"Re(P(k|| = {kpara}))",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')

shotDirectory = targetDir.split('/')[-1]
#ax.set_title(f'{shotDirectory}')
fig.tight_layout()

plt.savefig(f'{targetDir}/kpara{kpara}P_{shotDirectory}.jpg', dpi=300)

#plt.show()