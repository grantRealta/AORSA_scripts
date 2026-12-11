import numpy as np
import matplotlib.pyplot as plt
import f90nml

import helperFunctions as helper
import getTargetInfo
targetDir = getTargetInfo.getTargetDir()

inFilePath = f'{targetDir}/aorsa2d.in'
nml = f90nml.read(inFilePath)

fieldsDict = helper.getFieldsDictionary(vtkFileName= 'Efield_2D.vtk')

rs = fieldsDict['R']
zs = fieldsDict['Z']
reEplus = fieldsDict['re_eplus']

rs = np.concatenate((-rs[::-1], rs))
reEplus = np.concatenate((reEplus[::-1, :], reEplus), axis=0)

fig,ax = plt.subplots(figsize = (10,4))

vlim = np.nanmax(reEplus)
pcm = plt.pcolormesh(zs, rs, reEplus, shading="auto", cmap = 'bwr', vmin = -vlim, vmax = vlim)
cb = fig.colorbar(pcm, ax=ax, label="E plus",shrink = 0.7)

helper.addResonanceCurve(ax, nml['aorsa2din']['freqcy'])

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')
#plt.show()


from waveletProcessing import kwavelet_1d, grid_spacing, plot_xk

dz = grid_spacing(zs)
kz = np.linspace(-40, 40, 161)        # signed; |k| <= Nyquist (40 m^-1)
iR = 0                                # innermost row, R = 0.021 m

E_plus = fieldsDict['re_eplus'] + 1j * fieldsDict['im_eplus']
E_minus = fieldsDict['re_eminus'] + 1j * fieldsDict['im_eminus']
E_par = fieldsDict['Real_eb'] + 1j * fieldsDict['Imag_eb']

tempDict = {'E_plus': E_plus, 
            'E_minus': E_minus, 
            'E_par': E_par}

P = {}
for name in ("E_plus", "E_minus", "E_par"):
    _, W = kwavelet_1d(tempDict[name][iR, :], dz, k=kz, c0=5.0, k0=5.0)   # transform along Z
    P[name] = np.abs(W)**2                                     # shape (nk, nZ)

P_perp = P["E_plus"] + P["E_minus"]
P_tot  = P_perp + P["E_par"]

fig,ax = plt.subplots()
plot_xk(zs, kz, P_tot, ax = ax, xlabel="Z (m)", ylabel=r"$k_Z$ (m$^{-1}$)")

shotDirectory = targetDir.split('/')[-1]
ax.set_title(f'{shotDirectory}')
fig.tight_layout()


plt.savefig(f'{targetDir}/wavelet_{shotDirectory}.jpg', dpi=300)
plt.show()

