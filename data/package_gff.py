import os
import pandas as pd
import sys
import multiprocessing as mp
from tqdm.auto import tqdm
import gzip
import json

CHUNKSIZE=2000
#INFILE=sys.argv[1]
INFILE='GRCh38_latest_genomic.gff.gz'
CONVERTER_INFILE='ensembl_ncbi_converter_latest.tsv.gz'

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
    catted=catted[ catted.seqname.str.startswith('NC') ].copy()

    return  catted

def write_converter(converter_dict,fp) :
    with gzip.open(fp,'wb') as f :
        f.write(json.dumps(converter_dict).encode())

dandv=lambda k : _versionless(dekey(k))
def make_x2p(df) :
    write_converter(df.assign(Parent=df.Parent.apply(dandv)).set_index('Parent').ID.apply(dandv).to_dict(),'x2p.json.gz')
def make_p2x(df) :
    write_converter(df.assign(ID=df.ID.apply(dandv)).set_index('ID').Parent.apply(dandv).to_dict(),'p2x.json.gz')
def make_e2s(df) :
    write_converter(df.assign(GeneID=df.GeneID.astype(int)).set_index('GeneID').Name.to_dict(),'e2s.json.gz')
def make_s2e(df) :
    write_converter(df.assign(GeneID=df.GeneID.astype(int)).set_index('Name').GeneID.to_dict(),'s2e.json.gz')
def make_sym2mane(df) :
    df=df[ df.tag.str.contains('MANE Select',na=False) ].copy()
    write_converter(df.set_index('gene').ID.apply(dandv).to_dict(),'sym2mane.json.gz')
def make_mane2sym(df) :
    df=df[ df.tag.str.contains('MANE Select',na=False) ].copy()
    write_converter(df.assign(ID=df.ID.apply(dandv)).set_index('ID').gene.to_dict(),'mane2sym.json.gz')
def make_x2enst(df) : 
    df=df.dropna(subset='Ensembl')
    df=df.assign(ID=df.ID.apply(dandv),Ensembl=df.Ensembl.apply(_versionless))
    write_converter(df.set_index('ID').Ensembl.to_dict(),'x2enst.json.gz')
def make_enst2x(df) : 
    df=df.dropna(subset='Ensembl')
    df=df.assign(ID=df.ID.apply(dandv),Ensembl=df.Ensembl.apply(_versionless))
    write_converter(df.set_index('Ensembl').ID.to_dict(),'enst2x.json.gz')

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

if __name__ == '__main__':

    exon_chunks = []
    rna_chunks = []
    gene_chunks = []
    cds_chunks = []

    with mp.Pool(processes=8) as p:
        print('Organizing ...')
        cts = tqdm(p.imap_unordered(shabti, csv_reader), total=total_chunks)
        for exon_ch, rna_ch, gene_ch, cds_ch in cts:
            exon_chunks.append(exon_ch)
            rna_chunks.append(rna_ch)
            gene_chunks.append(gene_ch)
            cds_chunks.append(cds_ch)

    gene = pd.concat(gene_chunks, ignore_index=True)
    cds = pd.concat(cds_chunks, ignore_index=True)
    rna = pd.concat(rna_chunks, ignore_index=True)
    exon = pd.concat(exon_chunks, ignore_index=True)

    print('    Done.')

    print('Filtering ...')
    valid_biotypes=[ s for s in gene.gene_biotype.unique() if 'RNA' not in s  ]
    gene=sanitize(gene.query('gene_biotype in @valid_biotypes').copy())
    valid_genes=gene.ID.unique()

    rsrc=[ s for s in rna.source.unique() if 'RefSeq' in s]
    rna=sanitize(rna.query('(Parent in @valid_genes) and (source in @rsrc)').copy())
    rna=rna.dropna(subset='transcript_id')

    rnaids=rna.ID.unique()
    exon=sanitize(exon.query('Parent in @rnaids').copy())
    cds=sanitize(cds.query('Parent in @rnaids').copy())
    print('    Done.')

    with mp.Pool(processes=3) as p :
        print('Writing tables ...')
        _=p.starmap(write_pq,[  (exon,'exon.feather'),
                                   (rna,'rna.feather'),
                                   (gene,'gene.feather'),
                                   (cds,'cds.feather') ])
        print('    Done.')

        print('Writing converters ...')

        ares_make_x2p=p.apply_async(make_x2p,[cds,])
        ares_make_p2x=p.apply_async(make_p2x,[cds,])
        ares_make_e2s=p.apply_async(make_e2s,[gene,])
        ares_make_s2e=p.apply_async(make_s2e,[gene,])
        ares_make_sym2mane=p.apply_async(make_sym2mane,[cds,])
        ares_make_mane2sym=p.apply_async(make_mane2sym,[cds,])
        ares_make_x2enst=p.apply_async(make_x2enst,[rna,])
        ares_make_enst2x=p.apply_async(make_enst2x,[rna,])

        ares_make_x2p.get()
        ares_make_p2x.get()
        ares_make_e2s.get()
        ares_make_s2e.get()
        ares_make_sym2mane.get()
        ares_make_mane2sym.get()
        ares_make_x2enst.get()
        ares_make_enst2x.get()

        print('    Done.')
        sys.exit(0)


    #sanitize(pd.concat(exon_chunks)).to_hdf('gff.hdf',key='exon')
    #sanitize(pd.concat(rna_chunks)).to_hdf('gff.hdf',key='mRNA')
    #sanitize(pd.concat(cds_chunks)).to_hdf('gff.hdf',key='CDS')
    #sanitize(pd.concat(gene_chunks)).to_hdf('gff.hdf',key='gene')
