import numpy as np
import matplotlib.pyplot
import getTargetInfo
import pyvista as pv
import getGfileDict

m_H = 1.67e-27
q_0 = 1.602e-19

def get_Efield2D_object(targetDir = None):
    if targetDir == None:
        targetDir = getTargetInfo.getTargetDir()

    Efield2D = pv.read(f'{targetDir}/Efield_2D.vtk')

    return Efield2D

def addResonanceCurve(ax, f, m = m_H, q = q_0,targetDir = None, color = 'cyan'):
    if targetDir == None:
        targetDir = getTargetInfo.getTargetDir()
    gfileDict = getGfileDict.getGfileDict(targetDir = targetDir)

    rgrid = gfileDict["rgrid"]
    zgrid = gfileDict["zgrid"]
    B_zGrid = gfileDict["bzrz"]
    B_TGrid = gfileDict["btrz"]
    B_rGrid = gfileDict["brrz"]

    B_totstrength = np.sqrt(np.square(B_zGrid) + np.square(B_rGrid) + np.square(B_TGrid))

    rgrid = np.concatenate((-rgrid[::-1], rgrid))
    B_totstrength = np.concatenate((B_totstrength[:,::-1], B_totstrength), axis=1)

    B_res = 2*np.pi*f*m/q

    ax.contour(zgrid, rgrid, B_totstrength.T, levels = [B_res], lw = 2, colors = color)
