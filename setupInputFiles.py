#!/usr/bin/env python3

import f90nml
import numpy as np
import matplotlib.pyplot as plt
import os, sys
from scipy.interpolate import interp1d
from pathlib import Path

abspath = os.path.abspath(__file__)
dname = os.path.dirname(abspath)
os.chdir(dname)
currentdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(currentdir)
sys.path.append(parentdir)

import getTargetInfo
import shotToEqdsk

scripts_location = '/global/homes/g/grutherf/codes/AORSA_scripts'

class InputFileHelper:

    def __init__(self, targetDir = None,  
                 aorsa_edits = None,
                 aorsa_template_name = 'aorsa2d.in',
                 aorsa_executable = "/global/cfs/cdirs/m4487/jwright/aorsa/xaorsa2d"
                ):

        if targetDir == None:
            self.targetDir = getTargetInfo.getTargetDir()
        else:
            self.targetDir = targetDir

        targetSplit = targetDir.split('/')
        idx = next(p for p, s in enumerate(targetSplit) if "batch" in s)
        self.parentShotDir = targetSplit[idx + 2]
        self.shot = self.parentShotDir.split('_')[1]
        self.machine = self.parentShotDir.split('_')[0]

        self.eqdskName = shotToEqdsk.getEqdskName(self.shot, self.machine)

        self.aorsa_edits = aorsa_edits
        self.aorsa_template_name = aorsa_template_name

        self.aorsa_edits['aorsa2din']['eqdsk'] = self.eqdskName

        self.numCores = self.aorsa_edits['aorsa2din']['nprow']*self.aorsa_edits['aorsa2din']['npcol']
        self.executable = aorsa_executable


    def copyInputFileTemplates(self):
        #if the target dir doesn't exist, either make one or break
        if not os.path.exists(self.targetDir):
            print(f'making dir {self.targetDir}')
            os.system(f'mkdir -p {self.targetDir}')

        print(f'copying in or overwriting input file templates')

        os.system(f'cp {scripts_location}/templates/{self.machine}_templates/{self.aorsa_template_name} {self.targetDir}/aorsa2d.in')
        os.system(f'cp {scripts_location}/templates/{self.machine}_templates/Ztable {self.targetDir}/Ztable')
        os.system(f'cp {scripts_location}/templates/{self.machine}_templates/grfont.dat {self.targetDir}/grfont.dat')
        os.system(f'cp {scripts_location}/aorsa_batch/{self.machine}_shots/{self.parentShotDir}/{self.eqdskName} {self.targetDir}/{self.eqdskName}')

        os.system(f'cp {scripts_location}/runAORSA.sh {self.targetDir}')
        os.system(f'cp {scripts_location}/aorsa.slurm {self.targetDir}')
        os.system(f'cd {self.targetDir} && chmod +x *.sh')

        self.setupSlurmScript()

    def setupSlurmScript(self):

        file_path = Path(f"{self.targetDir}/aorsa.slurm")

        cpus_per_task = int(256/self.numCores)
        

        lines = file_path.read_text().splitlines()

        lines[-1] = (
            f"srun -n {int(self.numCores)} -c {cpus_per_task} "
            f"--cpu_bind=cores {self.executable}"
        )

        file_path.write_text("\n".join(lines) + "\n")

    def setupAORSA(self):
        aorsaPath = f'{self.targetDir}/aorsa2d.in'

        nml = f90nml.read(aorsaPath)

        print(f'length of S_N_s: {len(nml['STATE']['S_N_S'])}')
        assert len(self.aorsa_edits['STATE']['S_N_S']) == 1087
        assert len(self.aorsa_edits['STATE']['S_N_S']) == len(self.aorsa_edits['STATE']['S_T_S'])

        for group in self.aorsa_edits.keys():
            for variable in self.aorsa_edits[group].keys():
                nml[group][variable] = self.aorsa_edits[group][variable]

        nml.write(aorsaPath, force=True)
    
        print(f"Wrote AORSA")

def main():
    pass


if __name__ == "__main__":
    main()