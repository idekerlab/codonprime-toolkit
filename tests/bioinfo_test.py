import warnings
import unittest
from codonprime import pypegpermuter as ppp
import numpy as np
import os
ppp.BLASTDB_PATH=os.path.abspath(os.path.join(os.path.split(__file__)[0],'..','data','blastdb','hg38'))
ppp.DATA_PATH=os.path.abspath(os.path.join(os.path.split(__file__)[0],'..','data'))+os.sep
import time

# for time_func
# Source - https://stackoverflow.com/a/71551604
# Posted by Stepan Starov, modified by community. See post 'Timeline' for change history
# Retrieved 2025-11-19, License - CC BY-SA 4.0

RETVAL_SIZE=2

def time_func(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        ##print('{: >30} : {:2.3}s   '.format(func.__name__,np.round(float(end-start),RETVAL_SIZE)))
        #print(' {:2.3}s  '.format(np.round(float(end-start),RETVAL_SIZE)))
        #print(f"{func.__name__}: {end - start:1.3}s")
        time.sleep(1e-1)
        return result
    return wrapper

print(__file__)

DATA=os.sep.join(__file__.split(os.sep)[:-2]+['data'])

class TestRemote(unittest.TestCase) : 

    @time_func
    def test_0_remote_symbol(self) : 
        ctxt=ppp.get_single('KRAS',12,'V',mode='remote')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_0_remote_geneid(self) : 
        ctxt=ppp.get_single(3845,12,'V',mode='remote')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_0_remote_xscript(self) :
        ctxt=ppp.get_single('NM_004985',12,'V',mode='remote')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_0_remote_protein(self) :
        ctxt=ppp.get_single('NP_004976',12,'V',mode='remote')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_1_remote_cosmic(self) : 
        ctxt=ppp.get_from_cosmic('COSV55497419')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_1_remote_clinvar_long(self) :
        ctxt=ppp.get_from_clinvar('NM_000410.4(HFE):c.845G>A (p.Cys282Tyr)')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_1_remote_clinvar_int(self) :
        ctxt=ppp.get_from_clinvar(9)
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_1_remote_clinvar_acc(self) : 
        ctxt=ppp.get_from_clinvar('VCV000000009.137')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

class TestLocal(unittest.TestCase) : 
    
    @time_func
    def test_0_hg38(self) : 
        self.assertIn('hg38.ndb',os.listdir(DATA+'/blastdb'))

    @time_func
    def test_0_csvs(self) : 
        self.assertIn('cds.feather',os.listdir(DATA))

    @time_func
    def test_1_local_symbol(self) : 
        ctxt=ppp.get_single('KRAS',12,'V',mode='local')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_1_local_geneid(self) : 
        ctxt=ppp.get_single(3845,12,'V',mode='local')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_1_local_xscript(self) :
        ctxt=ppp.get_single('NM_004985',12,'V',mode='local')
        self.assertGreater(len(ctxt),0)
        #self.assertEqual(len(ctxt[0]),RETVAL_SIZE)

    @time_func
    def test_2_tabular(self) : 
        ctxts=ppp.get_metatabular_local(os.path.join(DATA,'demo.txt'),table_type='house')
        self.assertGreater(len(ctxts),0)
        #self.assertEqual(len(ctxts[0]),RETVAL_SIZE)

    @time_func
    def test_3_tabular(self) : 
        ctxts=ppp.get_metatabular_local(os.path.join(DATA,'demo_braf.txt'),table_type='house')
        import pandas as pd
        df=pd.DataFrame(ctxts)
        self.assertGreater(df.design_type.eq('Strict').sum(),df.AA_reference.nunique()//2)

    @time_func
    def test_3_maf(self) : 
        ctxts=ppp.get_metatabular_local(os.path.join(DATA,'q10.maf'),table_type='maf')
        import pandas as pd
        df=pd.DataFrame(ctxts)
        self.assertGreater(df.design_type.eq('Strict').sum(),df.AA_reference.nunique()//2)

if __name__ == '__main__' : 
    unittest.main(verbosity=2,failfast=True,catchbreak=True)



