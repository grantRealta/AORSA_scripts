machine = 'Hammir'

if machine == 'Hammir':
    shot = 'zeroBeta'
    timeString = ''

    intermediaryDir = '15MHz_scoping/'

    topmostShotDir = f'/global/homes/g/grutherf/scratch/aorsa_batch/{machine}_shots/{machine}_{shot}{timeString}'
    targetDir = f'{topmostShotDir}/{intermediaryDir}{machine}_{shot}_15MHz_32x128_10kpara_antCent2_20Te_20Ti_1.57ne_0.1XH_0.1xkperpCutoff'


#returns the directory where the shot of interest is stored
def getTargetDir():
    return targetDir.strip()

#returns the machine where the shot is from (DIIID, WEST, etc)
def getMachine():
    print(f'machine: {topmostShotDir.split('/')[-1].split('_')[-2]}')
    return topmostShotDir.split('/')[-1].split('_')[-2]

def getShotNum():
    print(f'shotNum: {topmostShotDir.split('_')[-1]}')
    return topmostShotDir.split('_')[-1]

def getTopmostShotDir():
    return topmostShotDir