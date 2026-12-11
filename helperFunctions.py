import numpy as np
import matplotlib.pyplot
import getTargetInfo
import pyvista as pv
import getGfileDict
import re
import f90nml
import matplotlib.pyplot as plt

m_H = 1.67e-27
q_0 = 1.602e-19

def getDensityProfiles(targetDir = None):
    if targetDir == None:
        targetDir = getTargetInfo.getTargetDir()

    nml = f90nml.read(f'{targetDir}/aorsa2d.in')

    densityDict = {}

    names = nml['state']['s_s_name']
    s_nrho_n = nml['state']['s_nrho_n']
    s_rho_n_grid = nml['state']['s_rho_n_grid']
    rhos = s_rho_n_grid[:s_nrho_n]
    densityDict['rhos'] = rhos

    s_n_s = nml['state']['s_n_s']

    #fig,ax = plt.subplots()


    for i, name in enumerate(names):
        prof = s_n_s[i*181:i*181+s_nrho_n]
        densityDict[name] = prof

        #ax.plot(rhos, prof)

    #plt.show()
    return densityDict

def getSpeciesInfo(targetDir = None):
    if targetDir == None:
        targetDir = getTargetInfo.getTargetDir()
    
    nml = f90nml.read(f'{targetDir}/aorsa2d.in')

    qs = nml['state']['s_q_s']
    ms = nml['state']['s_m_s']
    names = nml['state']['s_s_name']

    return {'qs': qs, 'ms' : ms, 'names' : names}
    

def get_Efield2D_object(targetDir = None):
    if targetDir == None:
        targetDir = getTargetInfo.getTargetDir()

    Efield2D = pv.read(f'{targetDir}/Efield_2D.vtk')

    return Efield2D

def getFieldsDictionary(targetDir = None, vtkFileName= 'Efield_2D.vtk'):
    if targetDir == None:
            targetDir = getTargetInfo.getTargetDir()

    with open(f'{targetDir}/{vtkFileName}', "r") as fh:
        text = fh.read()

    def header(key):
        m = re.search(rf"^{key}\s+(.+)$", text, re.M)
        if m is None:
            raise ValueError(f"{key} not found")
        return [float(v) for v in m.group(1).split()]

    if not re.search(r"^DATASET\s+STRUCTURED_POINTS", text, re.M):
        raise ValueError("only DATASET STRUCTURED_POINTS is supported")
    nx, ny, nz = (int(v) for v in header("DIMENSIONS"))
    ox, oy, _ = header("ORIGIN")
    sx, sy, _ = header("SPACING")
    if nz != 1:
        raise ValueError("expected a 2D grid (nz = 1)")
    R = ox + sx * np.arange(nx)
    Z = oy + sy * np.arange(ny)
    npts = nx * ny

    """
    This splits the file on each scalars line
    Each block is a different field
    """
    fields = {}
    blocks = re.split(r"^SCALARS\s+", text, flags=re.M)[1:]
    for blk in blocks:
        lines = blk.split("\n")
        name = lines[0].split()[0]
        body = lines[1:]
        if body and body[0].startswith("LOOKUP_TABLE"):
            body = body[1:]
        vals = np.array(" ".join(body).split()[:npts], dtype=float)
        if vals.size != npts:
            raise ValueError(f"block {name}: {vals.size} values, expected {npts}")
        key, i = name, 2
        while key in fields:
            key, i = f"{name}_{i}", i + 1
        fields[key] = vals.reshape(ny, nx).T

    fields['R'] = R
    fields['Z'] = Z
    return fields

# """
# Complex field components from an AORSA Efield_2D.vtk.

# Returns dict with R, Z (1D), and complex [iR, iZ] arrays
#     'E_plus', 'E_minus', 'E_par'  (from re_/im_ eplus, eminus, Real_/Imag_eb)
# """
# def getPlusMinusParaEComponents(targetDir = None):
#     if targetDir == None:
#         targetDir = getTargetInfo.getTargetDir()

#     R, Z, f = getFieldsDictionary(targetDir = targetDir, vtkFileName= 'Efield_2D.vtk')
#     out = {"R": R, "Z": Z, "fields": f}
#     pairs = {"E_plus": ("re_eplus", "im_eplus"),
#              "E_minus": ("re_eminus", "im_eminus"),
#              "E_par": ("Real_eb", "Imag_eb")}
    
#     for k, (re_, im_) in pairs.items():
#         if re_ in f and im_ in f:
#             out[k] = f[re_] + 1j * f[im_]

#     return out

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

def addWall(ax, targetDir = None, color = 'grey'):
    if targetDir == None:
        targetDir = getTargetInfo.getTargetDir()
    gfileDict = getGfileDict.getGfileDict(targetDir = targetDir)

    rgrid = gfileDict["rgrid"]
    zgrid = gfileDict["zgrid"]
    rlim = gfileDict["xlim"]
    zlim = gfileDict["ylim"]

    ax.plot(zlim, rlim, color = color, linewidth = 2)
    ax.plot(zlim, -rlim, color = color, linewidth = 2)
