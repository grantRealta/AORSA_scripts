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

BfieldsDict = helper.getFieldsDictionary(vtkFileName='Bfield_2D.vtk')

rs = BfieldsDict['R']
zs = BfieldsDict['Z']

Bx = BfieldsDict['Bx']
By = BfieldsDict['By']
Bz = BfieldsDict['Bz']

B_mag = np.sqrt(Bx**2 + By**2 + Bz**2)
B_mag = B_mag[0,:]

zs = BfieldsDict['Z']

m_H = 1.67e-27

f_resH = 1.602e-19*B_mag/(2*np.pi*m_H)


fig,ax = plt.subplots()

ax.plot(zs, f_resH/1e6)
ax.plot(zs, f_resH*.9/1e6)
ax.plot(zs, f_resH*.8/1e6)

ax.axhline(15)

ax.set_ylabel('fundamental H res (MHz)')
ax.set_xlabel('z (m)')
ax.set_xlim([np.min(zs), np.max(zs)])

shotDirectory = targetDir.split('/')[-1]
fig.tight_layout()

plt.show()