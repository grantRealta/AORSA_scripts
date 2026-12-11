###
# A dictionary for each machine mapping the shot to the appropriate gfile
###

Hammir_eqdskDict = {
    'zeroBeta' : 'Hammir_200radRes.eqdsk'
                    }




#shotNum is a string
def getEqdskName(shotNum, machine):
    if machine == 'Hammir':
        return Hammir_eqdskDict[shotNum]  
