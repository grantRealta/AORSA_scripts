import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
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

nml = f90nml.read(f'{targetDir}/aorsa2d.in')
fieldsDict = helper.getFieldsDictionary(vtkFileName='Efield_2D.vtk')

rs = fieldsDict['R']
zs = fieldsDict['Z']
Eplus = fieldsDict['re_eplus'] + 1j*fieldsDict['im_eplus']   # complex amplitude

# mirror about the axis, same as before
rs = np.concatenate((-rs[::-1], rs))
Eplus = np.concatenate((Eplus[::-1, :], Eplus), axis=0)

# fixed color scale across all frames: |E| bounds Re(E e^{-iwt}) at every phase
vlim = 2e3#np.nanmax(np.abs(Eplus))

nFrames = 48
phases = np.linspace(0, 2*np.pi, nFrames, endpoint=False)   # endpoint=False -> seamless loop

fig, ax = plt.subplots(figsize=(10, 4))
pcm = ax.pcolormesh(zs, rs, np.real(Eplus), shading='auto', cmap='bwr', vmin=-vlim, vmax=vlim)
fig.colorbar(pcm, ax=ax, label=r"Re(E$_{+}e^{-i\omega t}$)", shrink=0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'], m = 1.67e-27)
helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'], m = 3.343e-27, color = 'tab:green')

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
#ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_xlim([-4.96,4.96])
ax.set_aspect('equal')
title = ax.set_title('')
fig.tight_layout()

def update(i):
    phase = phases[i]
    pcm.set_array(np.real(Eplus * np.exp(-1j*phase)).ravel())
    title.set_text(f'{shotDirectory}\n' + ''rf'$\omega t$ = {phase/np.pi:.2f}$\pi$')
    return pcm, title

anim = FuncAnimation(fig, update, frames=nFrames, interval=50, blit=False)
shotDirectory = targetDir.split('/')[-1]
anim.save(f'{targetDir}/Eplus_{shotDirectory}.gif', writer=PillowWriter(fps=20), dpi=120)
#plt.show()