import os
import pandas as pd
import sys
from tqdm.auto import tqdm
import gzip
import json

CHUNKSIZE=2000
#INFILE=sys.argv[1]
INFILE='GRCh38_latest_genomic.gff.gz'

linecount=0
with gzip.open(INFILE,'rb') as f: 
    for line in f :
        linecount+=1

total_chunks=(linecount // CHUNKSIZE) +1

csv_reader=pd.read_csv(INFILE,sep='\t',chunksize=CHUNKSIZE,comment='#',names=['seqname',
'source',
'feature',
'start',
'end',
'score',
'strand',
'frame',
'attribute'])

cds_chunks=list()
rna_chunks=list()
exon_chunks=list()
gene_chunks=list()


def _versionless(acc) :
    if '.' in acc : 
        return '.'.join(acc.split('.')[:-1])
    return acc

def dekey(idkey) : 
    return '-'.join(idkey.split('-')[1:])

def expand_attributes(attribute_string) : 
    attrs=attribute_string.split(';')
    attr_dict={ a[0] : a[1] for a in map(lambda s : s.split('='),attrs) }
    xref_dict={ xr[0] : xr[1] for xr in map(lambda s : s.split(':'),attr_dict.get('Dbxref','').split(',')) }

    attr_dict.update(xref_dict )
    attr_dict.pop('Dbxref',None)

    return attr_dict

always_droppable=[
        #cds
        'Note','exception','partial','start_range','end_range','transl_except','transl_table',
        'IMGT/GENE-DB','attribute','CCDS','inference'
        ]

def sanitize(catted) : 

    ct2=catted[ catted.columns[ ~(catted.isnull().all()) ] ].drop(always_droppable,errors='ignore',axis=1)
   #typemapping={ c : str if c not in {'start','end','GeneID'} else int 
   #            for c in ct2 }
   #nanvals={ c : pd.NA if c not in {'start','end','GeneID'} else -1
   #            for c in ct2.columns }
    #ct2=ct2[ ct2.columns[ ~ct2.isnull().all() ] ].fillna(nanvals).astype(typemapping)
    #ct2=ct2[ ct2.columns[ ~ct2.isnull().all() ] ].astype(typemapping)
    ct2=ct2[ ct2.columns[ ~(ct2.isnull().all()) ] ]
    return ct2

def chunker(chunk) : 
    aframe=pd.DataFrame(list(chunk.attribute.apply(expand_attributes).values)).set_axis(chunk.index,axis=0)
    catted=pd.concat([chunk,aframe],axis=1,ignore_index=False)

    return  catted

def write_converter(converter_dict,fp) :
    with gzip.open(fp,'wb') as f : 
        f.write(json.dumps(converter_dict).encode())

dandv=lambda k : _versionless(dekey(k))
def c1(df) : 
    write_converter(df.assign(Parent=df.Parent.apply(dandv)).set_index('Parent').ID.apply(dandv).to_dict(),'x2p.json.gz')
def c2(df) :
    write_converter(df.assign(ID=df.ID.apply(dandv)).set_index('ID').Parent.apply(dandv).to_dict(),'p2x.json.gz')
def c3(df) : 
    write_converter(df.assign(GeneID=df.GeneID.astype(int)).set_index('GeneID').Name.to_dict(),'e2s.json.gz')
def c4(df) : 
    write_converter(df.assign(GeneID=df.GeneID.astype(int)).set_index('Name').GeneID.to_dict(),'s2e.json.gz')
def c5(df) : 
    df=df[ df.tag.str.contains('MANE Select',na=False) ].copy()
    write_converter(df.set_index('gene').ID.apply(dandv).to_dict(),'sym2mane.json.gz')
def c6(df) : 
    df=df[ df.tag.str.contains('MANE Select',na=False) ].copy()
    write_converter(df.assign(ID=df.ID.apply(dandv)).set_index('ID').gene.to_dict(),'mane2sym.json.gz')

FEATURE_TYPES=( 'exon','mRNA','gene','CDS' )

def shabti(chunk) : 
    chunk=chunker(chunk.query('feature in @FEATURE_TYPES'))
    return tuple([chunk.query('feature == @f') for f in FEATURE_TYPES])

def write_pq(df,fp) : 
    df.reset_index(drop=True).to_feather(fp)

def dbg_gen(n) : 
    for x,ch in enumerate(csv_reader) : 
        yield ch
        if x > n : 
            break

import multiprocessing as mp
inQs={ k : mp.Queue() for k in FEATURE_TYPES }

def qiter(iqk) :
    inQ=inQs[iqk]
    while True : 
        ch=inQ.get()
        if ch is None : 
            return
        yield ch

def qconcat(iqk) : 
    return pd.concat(qiter(iqk))


with mp.Pool(processes=len(os.sched_getaffinity(0))) as p : 
    #cts=[ x for x in tqdm(p.imap_unordered(shabti,csv_reader),total=total_chunks) ]
    #cts=[ x for x in tqdm(p.imap_unordered(shabti,dbg_gen(100)),total=100) ]
    cts=tqdm(p.imap_unordered(shabti,csv_reader),total=total_chunks)
    #cts=tqdm(p.imap_unordered(shabti,dbg_gen(100)),total=100)

    print('Organizing ...')

    dares={ k : p.apply_async(qconcat,[k,]) for k in FEATURE_TYPES }
    for t in cts : 
        for e,k in enumerate(FEATURE_TYPES) : 
            inQs[k].put(t[e])

    for k in FEATURE_TYPES : 
        inQs[k].put(None)

    for k in FEATURE_TYPES : 
        inQs[k].close()

    #exon=pd.concat(exon_chunks)
    #rna=pd.concat(rna_chunks)
    #cds=pd.concat(cds_chunks)
    #gene=pd.concat(gene_chunks)

    #gene=dares['gene'].get().copy()
    #cds=dares['CDS'].get().copy()
    #rna=dares['mRNA'].get().copy()
    #exon=dares['exon'].get().copy()

    gene=dares['gene'].get()
    cds=dares['CDS'].get()
    rna=dares['mRNA'].get()
    exon=dares['exon'].get()

    print('    Done.')

print('Filtering ...')
valid_biotypes=[ s for s in gene.gene_biotype.unique() if 'RNA' not in s  ]
gene=sanitize(gene.query('gene_biotype in @valid_biotypes').copy())
valid_genes=gene.ID.unique()

rsrc=[ s for s in rna.source.unique() if 'RefSeq' in s]
rna=sanitize(rna.query('(Parent in @valid_genes) and (source in @rsrc)').copy())

rnaids=rna.ID.unique()
exon=sanitize(exon.query('Parent in @rnaids').copy())
cds=sanitize(cds.query('Parent in @rnaids').copy())
print('    Done.')

with mp.Pool(processes=len(os.sched_getaffinity(0))) as p : 
    print('Writing tables ...')
    _=p.starmap(write_pq,[  (exon,'exon.feather'),
                               (rna,'rna.feather'),
                               (gene,'gene.feather'),
                               (cds,'cds.feather') ])
    print('    Done.')

    print('Writing converters ...')

    ares_wc1=p.apply_async(c1,[cds,])
    ares_wc2=p.apply_async(c2,[cds,])
    ares_wc3=p.apply_async(c3,[gene,])
    ares_wc4=p.apply_async(c4,[gene,])
    ares_wc5=p.apply_async(c5,[cds,])
    ares_wc6=p.apply_async(c6,[cds,])

    ares_wc1.get()
    ares_wc2.get()
    ares_wc3.get()
    ares_wc4.get()
    ares_wc5.get()
    ares_wc6.get()

    print('    Done.')


#sanitize(pd.concat(exon_chunks)).to_hdf('gff.hdf',key='exon')
#sanitize(pd.concat(rna_chunks)).to_hdf('gff.hdf',key='mRNA')
#sanitize(pd.concat(cds_chunks)).to_hdf('gff.hdf',key='CDS')
#sanitize(pd.concat(gene_chunks)).to_hdf('gff.hdf',key='gene')
