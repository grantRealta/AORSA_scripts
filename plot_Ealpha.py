import numpy as np
import matplotlib.pyplot as plt

import helperFunctions as helper

Efield2D = helper.get_Efield2D_object()
print('x')
print(Efield2D.x)
print('y')
print(Efield2D.y)
print('z')
print(Efield2D.z)

rs = Efield2D.origin[0] + np.arange(Efield2D.dimensions[0]) * Efield2D.spacing[0]
zs = Efield2D.origin[1] + np.arange(Efield2D.dimensions[1]) * Efield2D.spacing[1]

E_alpha = Efield2D['Real_E_alpha'].reshape(Efield2D.dimensions[:-1], order="F")#[:,:,0]

rs = np.concatenate((-rs[::-1], rs))
E_alpha = np.concatenate((E_alpha[::-1, :], E_alpha), axis=0)

fig,ax = plt.subplots(figsize = (10,5))

pcm = plt.pcolormesh(zs, rs, E_alpha, shading="auto", cmap = 'bwr',vmin = -1e-7,vmax =1e-7)
cb = fig.colorbar(pcm, ax=ax, label="E alpha")

helper.addResonanceCurve(ax, 30e6)

ax.set_ylabel('r (m)')
ax.set_xlabel('z (m)')
ax.set_ylim([np.min(rs), np.max(rs)])
ax.set_xlim([np.min(zs), np.max(zs)])
ax.set_aspect('equal')
plt.show()