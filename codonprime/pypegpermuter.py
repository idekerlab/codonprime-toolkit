import os
import json
import sys
import yaml
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio import Entrez
import Bio.Align
from lxml import etree
from io import StringIO
from subprocess import call,run
import codonprime
from codonprime import mp,_get_core_count,logging,logger,tqdm
import numpy as np
from itertools import product
import hashlib
import swalign
import gzip
import pickle
import time
import http 
import re
COSMIC_SEARCH_URL='https://clinicaltables.nlm.nih.gov/api/cosmic/v4/search'
COSMIC_DF='AccessionNumber,GenomicMutationID,MutationID,MutationCDS,MutationAA'
BLASTDB_PATH=os.path.abspath(os.path.join(os.path.split(codonprime.__file__)[0],"../data/blastdb/hg38"))
DATA_PATH=os.path.abspath(os.path.join(os.path.split(codonprime.__file__)[0],"../data"))
SUB_WIN_LIMIT=30


if float(Bio.__version__) > 1.85 : 
    _bio_align_score_kws=dict(left_insertion_score=-10,
                              right_insertion_score=-10,
                              left_deletion_score=-0,
                              right_deletion_score=-0)
else : 
    _bio_align_score_kws=dict(
                              target_left_gap_score=-10,
                              target_right_gap_score=-10,
                              query_left_gap_score=-0,
                              query_right_gap_score=-0)

ALIGNER=Bio.Align.PairwiseAligner(match_score=2,
                                  mismatch_score=-1,
                                  open_gap_score=-3,
                                  extend_gap_score=-1,
                                  mode='global',
                                  **_bio_align_score_kws,
                                  )

Entrez.email='armitage@miskatonic.edu'
codon_chart={
  "A": ("GCT", "GCC", "GCA", "GCG"),
  "C": ("TGT", "TGC"),
  "D": ("GAT", "GAC"),
  "E": ("GAA", "GAG"),
  "F": ("TTT", "TTC"),
  "G": ("GGT", "GGC", "GGA", "GGG"),
  "H": ("CAT", "CAC"),
  "I": ("ATT", "ATC", "ATA"),
  "K": ("AAA", "AAG"),
  "L": ("TTA", "TTG", "CTT", "CTC", "CTA", "CTG"),
  "M": ("ATG",),
  "N": ("AAT", "AAC"),
  "P": ("CCT", "CCC", "CCA", "CCG"),
  "Q": ("CAA", "CAG"),
  "R": ("CGT", "CGC", "CGA", "CGG", "AGA", "AGG"),
  "S": ("TCT", "TCC", "TCA", "TCG", "AGT", "AGC"),
  "T": ("ACT", "ACC", "ACA", "ACG"),
  "V": ("GTT", "GTC", "GTA", "GTG"),
  "W": ("TGG",),
  "Y": ("TAT", "TAC"),
  "*": ("TAA", "TAG", "TGA"),
}
decodon_chart={ vv : k for k,v in codon_chart.items() for vv in v }

aa_symbol_convert={
 'Ala' : 'A' , 'Cys' : 'C' , 'Asp' : 'D' , 'Glu' : 'E' , 'Phe' : 'F' ,
 'Gly' : 'G' , 'His' : 'H' , 'Ile' : 'I' , 'Lys' : 'K' , 'Leu' : 'L' ,
 'Met' : 'M' , 'Asn' : 'N' , 'Pro' : 'P' , 'Gln' : 'Q' , 'Arg' : 'R' ,
 'Ser' : 'S' , 'Thr' : 'T' , 'Trp' : 'W' , 'Tyr' : 'Y' , 'Val' : 'V' ,
 'Ter' : '*' ,
}

chrom_acc_convert=dict(zip(
    list(range(1,23))+['X','Y','MT'],
    ['NC_000001', 'NC_000002', 'NC_000003', 'NC_000004', 'NC_000005',
    'NC_000006', 'NC_000007', 'NC_000008', 'NC_000009', 'NC_000010',
    'NC_000011', 'NC_000012', 'NC_000013', 'NC_000014', 'NC_000015',
    'NC_000016', 'NC_000017', 'NC_000018', 'NC_000019', 'NC_000020',
    'NC_000021', 'NC_000022', 'NC_000023', 'NC_000024', 'NC_012920']))


ref=dict(
exon=None,
rna=None,
cds=None,
gene=None,
)

converters=dict()

def load_gff(k,force=False) : 
    if (ref.get(k) is None) or force :
        #ref[k]=pd.read_csv(DATA+k+'.csv.gz',low_memory=False,keep_default_na=False)
        #ref[k]=pd.read_parquet(DATA+k+'.parquet',engine='fastparquet')
        ref[k]=pd.read_feather(os.path.join(DATA_PATH,k+'.feather'))
    return ref[k]

def load_converter(key,force=False) : 
    if (converters.get(key) is None) or force : 
        with gzip.open(os.path.join(DATA_PATH,key+'.json.gz'),'rb') as f : 
            converters[key]=json.loads(f.read().decode())

        if key == 'e2s' : 
            converters['e2s']={ int(k) : v for k,v in converters['e2s'].items() }
        if key == 's2e' : 
            converters['s2e']={ k : int(v) for k,v in converters['e2s'].items() }

    return converters[key]

def save_hs(necessaries,path) :
    with open(path,'wb') as f :
        pickle.dump(necessaries,f)

def load_hs(path) :
    with open(path,'rb') as f :
        necessaries=pickle.load(f)
    return necessaries


_smat=swalign.NucleotideScoringMatrix(2,-1)
_aligner=swalign.LocalAlignment(_smat,globalalign=True,gap_penalty=-3,gap_extension_penalty=-3)

def smells_like_protein_accession(identifier) : 
    if str(identifier).startswith('NP_') : return True
    if str(identifier).startswith('XP_') : return True
    return False

def smells_like_transcript_accession(identifier) : 
    if str(identifier).startswith('NM_') : return True
    if str(identifier).startswith('XM_') : return True
    return False

def smells_like_clinvar_accession(identifier) : 
    if str(identifier).startswith('VCV') : return True
    return False

def smells_like_ensembl_transcript(identifier) :
    if str(identifier).startswith('ENST') : return True
    return False

def remote_eid_from_symbol(symbol) : 
    esr=Entrez.esearch(
                db='gene',
                retmax=1,
                term=symbol+'[symbol] 9606[TaxID]',
                )
    time.sleep(1e-2)
    searchresult=Entrez.read(esr)
    eid=searchresult['IdList'][0]
    try :
        int(eid)
    except ValueError : 
        raise ValueError('Symbol {} could not be converted into Entrez Gene ID'.format(symbol))
    return eid

def remote_xscript_to_protein(xscript_acc) : 
    try: 
        esr=Entrez.elink(
            db='protein',
                dbfrom='nuccore',
                id=xscript_acc,
                retmode='xml',
                idtype='acc',
                linkname='nuccore_protein'
        )
    except (RuntimeError,Entrez.URLError) as e : 
        raise e("Connection issue with NCBI for {}".format(xscript_acc))

    time.sleep(1e-2)
    linkresult=Entrez.read(esr)

    prot_acc=linkresult[0]['LinkSetDb'][0]['Link'][0]['Id']
    return prot_acc

def _dtint(arg) : 
    try :
        int(arg) 
        return True
    except ValueError : 
        return False

def validate_site(site) : 
    try :
        ispos= site > 0 
    except ValueError : 
        return False
    return ispos

def validate_dest(dest) : 
    return dest in codon_chart.keys()

def remote_gene_to_mane(gene_identifier) : 
        if _dtint(gene_identifier) : 
            geneid=gene_identifier
        else: 
            geneid=remote_eid_from_symbol(gene_identifier)

        esr=Entrez.elink(
                        db='protein',
                        dbfrom='gene',
                        id=str(geneid),
                        retmode='xml',
                        idtype='acc',
                        term=' "MANE Select"[keyword]',
                        linkname='gene_protein_refseq'
                    )

        time.sleep(1e-2)
        linkresult=Entrez.read(esr)

        prot_acc=linkresult[0]['LinkSetDb'][0]['Link'][0]['Id']
        return prot_acc


def _versionless(acc) :
    if type(acc) in {int,float} : return acc
    if '.' in acc : 
        return '.'.join(acc.split('.')[:-1])
    return acc

def extract_exons(featdict) : 

    elist=list()

    for interval in featdict.get('GBFeature_intervals',list()) : 
        elist.append([  int(interval.get('GBInterval_from','-1')),
                        int(interval.get('GBInterval_to','-1'))
                        ])

    return np.array(elist,dtype=int) 

def extract_symbol(featdict) :
    for q in featdict.get('GBFeature_quals',list()) : 
        if q.get('GBQualifier_name','') == 'gene' : 
            return q.get('GBQualifier_value','no_symbol')
    return 'no_symbol'


def remote_protein_to_refseqgene(protein_acc):
    """Resolve a protein to a RefSeqGene, with a Gene ID fallback."""
    def links(dbfrom, db, identifier, linkname=None, term=None, idtype=None):
        params = dict(dbfrom=dbfrom, db=db, id=identifier, retmode='xml')
        if linkname is not None:
            params['linkname'] = linkname
        if term is not None:
            params['term'] = term
        if idtype is not None:
            params['idtype'] = idtype
        with Entrez.elink(**params) as handle:
            records = Entrez.read(handle)
        return list(dict.fromkeys(
            str(link['Id'])
            for record in records
            for group in record.get('LinkSetDb', [])
            if linkname is None or group.get('LinkName') == linkname
            for link in group.get('Link', [])
        ))

    candidates = links('protein', 'nuccore', protein_acc,
                       term='RefSeqGene[keyword]', idtype='acc')
    if candidates:
        return candidates[0].split('.')

    logger.info('Direct protein-to-RefSeqGene link unavailable for %s; trying Gene ID.',
                protein_acc)
    with Entrez.esearch(db='protein',
                        term=str(protein_acc) + '[Accession]') as handle:
        protein_ids = Entrez.read(handle).get('IdList', [])
    if len(protein_ids) != 1:
        raise ValueError('Expected one NCBI protein UID for {}; found {}'.format(
            protein_acc, protein_ids))

    gene_ids = links('protein', 'gene', protein_ids[0], linkname='protein_gene')
    if not gene_ids:
        raise ValueError('No NCBI Gene ID found for {}'.format(protein_acc))

    for gene_id in gene_ids:
        candidates = links('gene', 'nuccore', gene_id,
                           linkname='gene_nuccore_refseqgene',
                           term='RefSeqGene[keyword]', idtype='acc')
        for candidate in candidates:
            record = get_refseqgene_record(candidate)
            # Verify the record contains the requested protein CDS.
            if any(
                feature.get('GBFeature_key') == 'CDS'
                and any(q.get('GBQualifier_name') == 'protein_id'
                        and _versionless(str(q.get('GBQualifier_value', '')))
                            == _versionless(str(protein_acc))
                        for q in feature.get('GBFeature_quals', []))
                for feature in record.get('GBSeq_feature-table', [])
            ):
                accession = str(record.get('GBSeq_accession-version') or candidate)
                return accession.split('.')

    raise ValueError('No RefSeqGene record containing protein {} found via Gene IDs {}'.format(
        protein_acc, gene_ids))


def get_refseqgene_record(rsg_acc) : 
    try : 
        efr=Entrez.efetch(
                        db='nuccore',
                        id=rsg_acc,
                        idtype='acc',
                        rettype='gb',
                        retmode='xml',
                    )
    except (RuntimeError,Entrez.URLError) as e : 
        raise e("Connection issue with NCBI for {}".format(rsg_acc))
    time.sleep(1e-2)
    return Entrez.read(efr)[0]

def extract_necessaries_from_rsg_record(rsg,acc) :

    ntseq=rsg.get('GBSeq_sequence','').upper()

    if len(ntseq) < 1 : 
        raise ValueError('NT sequence could not be found in gene record.')

    #cds_iter=filter(lambda fd : fd.get('GBFeature_key','') == 'CDS',featlist)
    #fd_iter_thru_qualifiers=map(lambda fd : iter(fd['GBFeature_quals']),cds_iter)
    ## the above is an iterable of iterables
    #filter_qualifiers=map(filter(lambda qi : any([ q.get('GBQualifier_value') == acc for q in qi ])),
    #                             fd_iter_thru_qualifiers)


    exons_found=False
    src_found=False
    featlist=rsg.get('GBSeq_feature-table',list())
    acc_cds_feat=dict()
    src_feat=dict()
    src_from=1
    for featdict in featlist  : 
        if featdict.get('GBFeature_key','') == 'CDS' : 
            for q in featdict.get('GBFeature_quals',list()) : 
                if _versionless(str(q.get('GBQualifier_value',''))) == acc : 
                    acc_cds_feat=featdict
                    exons_found=True
                    sys.stdout.flush()
                    break
        if featdict.get('GBFeature_key','')=='source' : 
            intervals=featdict.get('GBFeature_intervals',[dict(),])[0]
            src_from=intervals.get('GBInterval_from',0)
            #srcto=intervals.get('GBInterval_to',len(ntseq))
            src_found=True
            sys.stdout.flush()
        if exons_found and src_found: 
            break
    else : 
        raise ValueError('Accession {} could not be found in gene record'.format(acc))

    exons=extract_exons(acc_cds_feat)
    name=extract_symbol(acc_cds_feat)
    strand='-' if any(map(lambda keys : 'GBInterval_iscomp' in keys,acc_cds_feat.get('GBFeature_intervals',[dict(),]))) \
            else '+'

    retdict=dict(
        name=name,
        acc=acc,
        ntseq=ntseq,
        exons=exons,
        strand=strand,
        startcoord=src_from,
    )

    return retdict

def from_clinvar_xml(identifier) : 
    if _dtint(identifier) : 
        use_identifier='VCV{:0>9d}'.format(int(identifier))
    else : 
        use_identifier=identifier

    h=Entrez.efetch(db='clinvar',id=use_identifier,retmode='xml',idtype='acc',rettype='vcv')
    x=etree.parse(h)
    vararch=x.findall('.//VariationArchive')[0]
    return parse_clinvar_long(vararch.attrib['VariationName'])

def parse_clinvar_long(clinvar_variant_name) : 

    transcript=clinvar_variant_name.split('.')[0] # will be versionless

    protchange=clinvar_variant_name.split('p.')[-1][:-1]
    start_aa=aa_symbol_convert.get(protchange[:3],'UNK_AA')
    installed_aa=aa_symbol_convert.get(protchange[-3:],'UNK_AA')
    res_no=protchange[3:-3]

    nt_original,nt_installed=parse_cds_change(clinvar_variant_name)

    return dict(identifier=transcript,res_number=res_no,
                dest_aa=installed_aa,nt_original=nt_original,
                nt_installed=nt_installed,nts_are_strand_aware=False)

def get_from_clinvar(clinvar_identifier) : 
    if smells_like_transcript_accession(clinvar_identifier) : 
        return get_single(mode='remote',**parse_clinvar_long(clinvar_identifier))
    return get_single(mode='remote',**from_clinvar_xml(clinvar_identifier))

def parse_hgvsp_short(hgvsp_short) :

    protchange=hgvsp_short.split('p.')[-1]
    start_aa=protchange[0]
    installed_aa=protchange[-1]
    res_no=protchange[1:-1]

    return (res_no,installed_aa)

def parse_hgvsp_long(hgvsp_long) :

    m=re.search(r'p\.([A-Za-z]+)([0-9]+)([A-Za-z\*]+)',hgvsp_long)

    if m is None : return ('UNK_AA',-1,'UNK_AA')

    protchange=m.groups()
    start_aa=aa_symbol_convert.get(protchange[0],'UNK_AA')
    installed_aa=aa_symbol_convert.get(protchange[-1],'UNK_AA')
    res_no=int(protchange[1])

    return (start_aa,res_no,installed_aa)

def parse_cds_change(cds_change) :

    m=re.search(r'c\.[0-9]+([ACGT]+)>([ACGT]+)',cds_change)
    if m is None : 
        raise ValueError('Unable to extract nucleotides from CDS (long-style) {}'.format(cds_change))
    nt_original,nt_installed=m.groups()
    return nt_original,nt_installed

import requests
def get_from_cosmic(cosmic_identifier) :
    cosmic_resp=requests.get(
            url=COSMIC_SEARCH_URL,
            params={
                'terms'   : cosmic_identifier,
                'sf'      : 'GenomicMutationID',
                'df'      : COSMIC_DF,
                'grchv'   : 38, #NOTE
                'maxList' : 500,
                })
    cosmic_resp_j=json.loads(cosmic_resp.content.decode())
    cosmic_goods=dict(zip(COSMIC_DF.split(','),cosmic_resp_j[-1][0]))
    xid=_versionless(cosmic_goods['AccessionNumber'])
    res_no,installed_aa=parse_hgvsp_short(cosmic_goods['MutationAA'])
    nt_original,nt_installed=parse_cds_change(cosmic_goods['MutationCDS'])

    
    

    esr=Entrez.esearch(
                db='protein',
                term='{} AND RefSeq'.format(xid),
                retmode='xml',
                idtype='acc',
    )
    time.sleep(1e-2)
    esearch_results=Entrez.read(esr)

    protein_id=_versionless(esearch_results['IdList'][0])

    return get_single(protein_id,res_no,installed_aa,nt_original=nt_original,nt_installed=nt_installed,nts_are_strand_aware=False)

def core_remote_retrieval(identifier,res_number,dest_aa) : 
    if smells_like_protein_accession(identifier) : 
        acc=_versionless(identifier) 
    elif smells_like_transcript_accession(identifier) : 
        acc=_versionless(remote_xscript_to_protein(_versionless(identifier)))
    else : 
        acc=_versionless(remote_gene_to_mane(identifier))

    rsg_acc=remote_protein_to_refseqgene(acc)
    rsg=get_refseqgene_record(rsg_acc)
    guts=extract_necessaries_from_rsg_record(rsg,acc)
    return guts


#def _variant_is_sane(v) : 
def _variant_is_sane(t) : 
    p,v=t
    if v.endo_nt == v.dest_nt : 
        return False
    if len(v.endo_nt) > 40 : 
        return False
    return True

_context_rc_pattern=re.compile(r'([AGTC]+)\(([AGTC]+)/([AGTC]+)\)([AGTC]+)')
def _context_rc(context) : 
    grps=_context_rc_pattern.match(context).groups()
    return ''.join([
        qrc(grps[3]),
        '(',
        qrc(grps[1]),
        '/',
        qrc(grps[2]),
        ')',
        qrc(grps[0]),
        ])


def _str_find_all(S,sub) : 
    foundat=-2
    while ( foundat := S.find(sub,max(foundat+1,0)) ) != -1   : 
        yield foundat

_decontext_pattern=re.compile(r'([AGTC]+)\(([AGTC]+)/[AGTC]+\)([AGTC]+)')
def _context_has_sense_pam(ctxt) : 

    editstart=ctxt.find('(')
    decontexted=''.join(_decontext_pattern.match(ctxt).groups())

    return next(filter( lambda d : d < editstart+5, # since the first NT matched is # 5 (with 1-indexed RTT)
                      _str_find_all(decontexted,'GG')),None) is not None

def _unique_variants(variant_iter): 

    seen=set()
    #for v in variant_iter : 
    for p,v in variant_iter : 
        if v._udef() in seen : 
            continue
        seen.add(v._udef())
        yield (p,v)

def _permuted_variant_gen(hs,variant_generator) : 
    for p,v in variant_generator : 
        yield(iter([(p,v)]))
        pams=hs.pams_for_variant(v,max_dist=SUB_WIN_LIMIT+5)
        #if logger.level >= logging.DEBUG : 
            #logger.debug('    pams {} : {}'.format(v,len(pams)))
        for p in pams : 
            #yield hs.permute(v,*p,sub_win_limit=SUB_WIN_LIMIT)
            for permutant in hs.permute(v,*p,sub_win_limit=SUB_WIN_LIMIT): 
                yield [(p,permutant)]

def core_context_generation(res_number,dest_aa,hs,base_reference=None,nt_original="",nt_installed="") : 

    try : 

        starttime=time.time()

        if type(hs) == str : 
            realhs=HybridSequence(**load_hs('/tmp/'+hs+'.pickle'))
        else :
            realhs=hs

        if base_reference is None : 
            base_reference='_'.join([realhs.name,str(res_number),dest_aa])

        vs=filter(_variant_is_sane,realhs.gen_vcs_by_aa(int(res_number),str(dest_aa))) # now a generator
        if logger.level <= logging.DEBUG : 
            vs=list(vs)
            logger.debug('    vs : {}'.format(len(vs)))
        from itertools import chain
        from functools import partial
        #permute_args=zip(vs,map(partial(realhs.pams_for_variant,max_dist=SUB_WIN_LIMIT+5),vs)) # each item is a (variant,[ (pam site idx, strand),... ])
        #logger.info('Set up permutation generator')
        v2s=chain.from_iterable(_permuted_variant_gen(realhs,vs))
        if logger.level <= logging.DEBUG : 
            v2s=list(v2s)
            logger.debug('    v2s : {}'.format(len(v2s)))
        #v3s=_unique_variants(filter(lambda v : v.endo_nt != v.dest_nt,map(fix_vc,v2s)))
        v3s=_unique_variants(filter(lambda t : t[1].endo_nt != t[1].dest_nt,map(fix_vc,v2s)))

        if logger.level <= logging.DEBUG : 
            v3s=list(v3s)
            logger.debug('    v3s : {}'.format(len(v3s)))

        outlist=list()
        #for e,v in enumerate(v3s) : 
        for e,t in enumerate(v3s) : 
            pam,v=t
            is_flex=lambda v : (v.endo_nt != nt_original) or (v.dest_nt != nt_installed)
            ctxt=v.to_context(realhs)
            suf=''
            for flip in (False,True) : 
                if flip : 
                    ctxt=_context_rc(ctxt)
                    suf='r'

                if realhs.strand == '+' and not flip : 
                    sequence_is_sense=True
                elif realhs.strand == '-' and not flip : 
                    sequence_is_sense=False
                elif realhs.strand == '-' and flip : 
                    sequence_is_sense=True
                elif realhs.strand == '+' and flip : 
                    sequence_is_sense=False
                else : 
                    raise ValueError('fishiness with strandedness')

                if not _context_has_sense_pam(ctxt) : continue
                time_context_passed=time.time()

                if pam[1] == '-' : 
                    intended_spacer=qrc(realhs.ntseq[ pam[0]+1 : pam[0]+21 ])
                elif pam[1] == '+' : 
                    intended_spacer=qrc(realhs.ntseq[pam[0]-20:pam[0]])
                elif pam[1] == 'NA' : 
                    intended_spacer=''
                else : 
                    raise ValueError('Cannot interpret PAM {}'.format(pam))



                outlist.append((
                     {
                      'editseq' : ctxt ,
                      'design_type' : 'Flex' if is_flex(v) else 'Strict',
                      'AA_reference' : base_reference ,
                      'sequence_name' : base_reference+'_'+'{:0>3}'.format(e)+suf ,
                      'sequence_is_sense' : sequence_is_sense, 
                      'intended_spacer' : intended_spacer
                     #'time_var_parsing_begun' : time.strftime('%Y-%m-%d %H:%m:%s',time.localtime(starttime)) ,
                     #'time_context_passed' : time.strftime('%Y-%m-%d %H:%m:%s',time.localtime(time_context_passed)) ,
                     #'dtime_from_parsing' : time_context_passed-starttime ,
                      } | v.to_dict()
                ))
    except BaseException as e : 
        print('\nException in {}: {} -> {}\n'.format(realhs.name,str(res_number),dest_aa))
        sys.stdout.flush()
        raise e

    return outlist


def get_single(identifier,res_number,dest_aa,nt_original="",nt_installed="",reference=None,nts_are_strand_aware=False,mode='remote') : 
    logger.debug('    Retrieving sequence information...')


    match mode.lower() : 
        case 'remote' : 
            guts=core_remote_retrieval(identifier,res_number,dest_aa)
        case 'local' :
            guts=core_local_retrieval_single(identifier,res_number,dest_aa)
        case _ :
            raise ValueError('"mode" must be "local" or "remote"')
    
    logger.debug('    Organizing sequence information...')
    hs=HybridSequence(**guts)
    if guts['strand'] == '-' and not nts_are_strand_aware :
        logger.debug('   Minus-strand nucleotides supplied without strand awareness')
        nt_original=qrc(nt_original)
        nt_installed=qrc(nt_installed)
    logger.debug('    Generating contexts...')
    cgs=core_context_generation(res_number,dest_aa,hs,base_reference=reference,nt_original=nt_original,nt_installed=nt_installed)
    logger.debug('    Done.')
    return cgs

def xscript_to_protein_local(xscripts) : 
    x2p=load_converter('x2p')
    if type(xscripts) == str : 
        return converters['x2p'].get(xscripts,'ERR_BAD_XSCRIPT')
    return list(map(converters['x2p'].get,xscripts))

def gene_to_mane_local(identifiers) : 

    if not pd.api.types.is_list_like(identifiers) : 
        identifiers=[identifiers,]

    sym2mane=load_converter('sym2mane')
    peek=identifiers[0]
    if _dtint(peek)   :
        e2s=load_converter('e2s')
        ol=list(map(sym2mane.get,map(e2s.get,map(int,identifiers))))
    else: 
        ol=list(map(sym2mane.get,identifiers))

    if len(identifiers) == 1 : 
        return ol[0]
    else : 
        return ol

def core_local_retrieval_single(identifier,res_number,aa) :
    if smells_like_protein_accession(identifier) : 
        acc=_versionless(identifier) 
    elif smells_like_transcript_accession(identifier) : 
        acc=_versionless(xscript_to_protein_local(_versionless(identifier)))
    else : 
        acc=_versionless(gene_to_mane_local(identifier))

    guts=get_necessaries_from_acc_single(acc)
    return guts

def get_necessaries_from_acc_single(protein_acc,name=None) :
    """ get nucleotide sequence from gff feature

        searches the gff table for [attribute] in the attribute column 
        (by pandas.Series.str.contains) and [feature] in the feature column.
        Finds the first and last nucleotide index for that feature 
        (potentially across multiple rows for genes w/ mutliple exons)
        and then uses blastdbcmd to retrieve nucleotides within that interval
        plus [padding] nucleotides on either side.
    """

    if name is None : name =_versionless(protein_acc)
    genome_acc,(winbound_left,winbound_right),exons,strand=_acc_to_fetchable(protein_acc)
    nts=get_nt_seq_single(genome_acc,[winbound_left,winbound_right])
    guts=dict(name=name,acc=genome_acc,ntseq=nts,exons=exons,strand=strand,startcoord=winbound_left)

    return guts

def get_nt_seq_single(acc,ntrange,blastdb_path=None) : 
    if blastdb_path is None : blastdb_path = BLASTDB_PATH
    sp=run(['blastdbcmd','-entry',acc,'-range',''.join([str(ntrange[0]),'-',str(ntrange[1])]),'-db',blastdb_path ],capture_output=True)
    sio=StringIO(sp.stdout.decode(encoding='utf-8'))
    sio.seek(0)
    entees=SeqIO.read(sio,format='fasta')
    es=str(entees.seq)
    return es

def _acc_to_fetchable(protein_acc,padding=100) : 
    cds=load_gff('cds')
    protein_acc=_versionless(protein_acc)
    relevant_rows=cds[ cds.protein_id.apply(_versionless).eq(protein_acc) ]
    if relevant_rows.shape[0] == 0 : 
        logger.warning('No valid exons for {}, which may be a pseudogene transcript.'.format(protein_acc))
        return None
    exons=relevant_rows[['start','end']].values
    #acc=(relevant_rows.seqname.iloc[0]).split('.')[0]
    genome_acc=_versionless(relevant_rows.seqname.iloc[0])
    strand=relevant_rows.strand.iloc[0]
    winbound_left=exons.min()-padding
    winbound_right=exons.max()+padding
    return (genome_acc,[winbound_left,winbound_right],exons,strand)

def batch_blastdbcmd(blastdbcmd_necessaries,blastdb_path=None) :
    if blastdb_path is None : blastdb_path = BLASTDB_PATH

    job_df=pd.DataFrame([ {'acc' : gacc, 'range' : '-'.join(map(str,w))} for gacc,w,exons,strand in blastdbcmd_necessaries ])
    job_df.to_csv('/tmp/blastjob.txt',sep=' ',header=False,index=False)
    blastout=run(['blastdbcmd','-entry_batch','/tmp/blastjob.txt','-db',blastdb_path,'-outfmt','%f','-out','/tmp/blastout'],
                 capture_output=True)
    from Bio import SeqIO
    with open('/tmp/blastout') as f : 
        seqs=SeqIO.parse(f,format='fasta')
        seq_strs=[ str(s.seq) for s in seqs ]

    if len(seq_strs) == 0 : 
        raise ValueError(blastout.stderr)

    return seq_strs

   #def _scan_vcf_info_for_symbol(vcf_info) : 
   #    infotags={ ss[0] : ss[1] for s in vcf_info.split(';') for ss in s.split('=') }
   #    geneinfo=infotags.get('GENEINFO','UNK_GENE:-1')
   #    return geneinfo.split(':')[0]


   #def _minivep(chrom,pos,protein)

   #def _vcf_prep(vcf) : 

   #    if type(vcf) == str : 
   #        reference_genome == ''
   #        with open(vcf,'r') as f: 
   #            for line in f.readlines() : 
   #                if not line.startswith('#') : break
   #                lsl=line.strip().lower()
   #                if 'reference' in lsl : 
   #                    reference_genome=lsl.split('=')[-1]
   #                    break

   #        if reference_genome not in {'grch38','hg18'} : 
   #            logger.warning("""Inferred reference genome "{}", which is not the most recent human genome assembly.
   #                              Verify that DATA is pointing to the correct genome assembly.""")
   #                    
   #        df=pd.read_csv(vcf,sep='\t',comment='#',names='CHROM POS ID REF ALT QUAL FILTER INFO'.split(' ')).rename(columns=str.lower)
   #    elif type(vcf) == pd.DataFrame :
   #        df=vcf.copy()
   #    else : 
   #        raise ValueError('`vcf` must be a pandas DataFrame or a string encoding a file path')

   #    sym2mane=load_converter('sym2mane')
   #    df['inferred_symbol']=df.INFO.apply(_scan_vcf_info_for_symbol)
   #    df['identifier']=df.inferred_symbol.map(sym2mane)

   #    num_issues=df[ df.inferred_symbol.eq('UNK_GENE') | df.identifier.isnull() ].shape[0]
   #    if num_issues > 0 : 
   #        logger.warning(""""Unable to map gene and/or protein for {} entries.
   #                           To fix this issue, populate the 'INFO' column with 'GENEINFO' values""".format(num_issues))

   #    df=df[ df.inferred_symbol.ne('UNK_GENE') & ~df.identifier.isnull() ].copy()





def _maf_prep(maf,use_xscript_for_reference=False) :


    if type(maf) == str : 
        df=pd.read_csv(maf,sep='\t',comment='#')
    elif type(maf) == pd.DataFrame :
        df=maf.copy()
    else : 
        raise ValueError('`maf` must be a pandas DataFrame or a string encoding a file path')

    if ('NCBI_Build' in df.columns) and not (df.iloc[0].NCBI_Build.lower() in {'hg18','grch38'}) : 
        logger.warning("""{} appears to refer to something other than the hg18/GRCh38 genome build.
        If this is intended, make sure you are using an appropriate blast database!""".format(df.iloc[0].NCBI_Build))

    df['Hugo_Symbol']=df.Hugo_Symbol.where(~df.Hugo_Symbol.isnull(),'!MISSING SYMBOL')
    df=df.dropna(subset=['HGVSp'])

    peek_xscript=df['Transcript_ID'].iloc[0]
    if smells_like_transcript_accession(peek_xscript) : 
        df['xscript']=df.Transcript_ID.apply(_versionless)
    elif smells_like_ensembl_transcript(peek_xscript) : 
        enst2x=load_converter('enst2x')
        df['xscript']=df.Transcript_ID.map(enst2x)
    else : 
        raise ValueError('Could not determine transcript identification format from identifier {}'.format(peek_xscript))

   #if 'RefSeq' in df.columns :
   #    df['xscript']=np.where(
   #            ~df.xscript.isnull(),
   #            df.xscript,
   #            df.RefSeq.apply(lambda x : _versionless(x.split(';')[0]) if type(x) == str else 'ERR'),
   #            )

    x2p=load_converter('x2p')
    df['identifier']=df.xscript.map(x2p)

    bad_xscript_frame=df[ df.identifier.isnull() | df.identifier.eq('ERR') ]
    nbads=bad_xscript_frame.shape[0]
    if nbads > 0 : 
        if nbads < 11 : 
            logger.warning("""Found the following {} unmappable AA variants: \n{}\n Omitting.\n""".format(nbads,'\n'.join(
                [ r.Transcript_ID + ' ('+r.Hugo_Symbol+') ' +r.HGVSp for r in bad_xscript_frame.itertuples() ])))
        else : 
            logger.warning("""Found {} unmappable AA variants.\n Omitting.\n""".format(nbads))
        logger.warning("""A common source of the issue is using Ensembl protein accessions with a (default) NCBI database,
                          since Ensembl tends to be more permissive in nominating transcripts.""")

    df=df[ ~df.identifier.isnull() & df.identifier.ne('ERR') ].copy()

    prot_goods=pd.DataFrame(
            data=list(df.HGVSp.apply(parse_hgvsp_long).values),
            columns=['original_aa','site','installed'],
            index=df.index,
            )
    df=df.join(prot_goods)
    df['nt_original']=df.Reference_Allele
    df['nt_installed']=np.where(df.Reference_Allele != df.Tumor_Seq_Allele1,df.Tumor_Seq_Allele1,df.Tumor_Seq_Allele2)
    if ('reference' not in df.columns) and use_xscript_for_reference : 
        df['reference']=df.Transcript_ID.apply(_versionless)+'_'+df.original_aa+df.site.astype(str)+df.installed
    elif ('reference' not in df.columns): 
        df['reference']=df.Hugo_Symbol+'_'+df.original_aa+df.site.astype(str)+df.installed

    predupclean=df.shape[0]
    df=df.drop_duplicates(subset=['reference','nt_original','nt_installed'])
    postdupclean=df.shape[0]

    if predupclean > postdupclean : 
        logger.warning("""Dropped {} instances of duplicated variants.
                       While AA variants with different installed NT sequences are 
                       not considered duplicates here, they will be so considered during
                       summarization, and you may notice that Strict/Flex definitions
                       are not handled as you would expect.""".format(predupclean-postdupclean))

    return df
    

def _tabular_prep(table) : 
    if type(table) == str : 
        df=pd.read_csv(table,sep='\t').rename(columns=str.lower)
    elif type(table) == pd.DataFrame :
        df=table.copy()
    else : 
        raise ValueError('`table` must be a pandas DataFrame or a string encoding a file path')

    coldiff={'site','installed','identifier'}-set(df.columns)
    if len(coldiff) > 0 : 
        raise ValueError('The following columns were not found in tabular input : {}'.format(repr(coldiff)))

    #1 make sure the identifiers are protein accs
    if 'reference' not in df.columns : 
        df['reference']=df.identifier.astype(str)+'_'+df.site.astype(str)+'_'+df.installed.astype(str)

    if 'nt_original' not in df.columns : 
        df['nt_original']=""
        df['nt_installed']=""

    peek=df['identifier'].iloc[0]
    if smells_like_protein_accession(peek) : 
        df['identifier']=df.identifier.apply(_versionless)
    elif smells_like_transcript_accession(peek) : 
        df['identifier']=df.identifier.map(xscript_to_protein_local)
    elif _dtint(peek) : # GeneID
        e2s=load_converter('e2s')
        sym2mane=load_converter('sym2mane')
        df['identifier']=df.identifier.map(e2s.get).map(sym2mane)
    else : # Symbol ? 
        sym2mane=load_converter('sym2mane')
        df['identifier']=df.identifier.map(sym2mane)

    return df

def _starccg(ccg_args) : 
    return core_context_generation(*ccg_args)

def _contexts_from_dataframe(frame,num_proc=None) : 
    frame=frame.sort_values('site',ascending=False)
    # this is a crude way of front-loading the longest sequences
    # so that the progress bar is not waiting an extremely long time
    # for a final very long sequence.

    jobs=[ (r.site,r.installed,r.identifier,r['reference'],r.nt_original,r.nt_installed) for x,r in frame.iterrows()]
    if num_proc is None : 
        num_proc=len(os.sched_getaffinity(0))

    if num_proc == 1 :
        contexts=[ core_context_generation(*j) for j in tqdm(jobs,total=len(jobs),bar_format='{l_bar}{bar}| [{elapsed}<{remaining}] {postfix}') ]
    else : 
        with mp.Pool(processes=num_proc) as p : 
            contexts=[ x for x in tqdm(p.imap_unordered(_starccg,jobs),total=len(jobs),bar_format='{l_bar}{bar}| [{elapsed}<{remaining}] {postfix}') ]

    from functools import reduce
    contexts=reduce(list.__add__,contexts)

    return contexts

def get_metatabular_local(table,table_type='house',blastdb_path=None,use_xscript_for_reference=False,num_proc=None) : 
    if blastdb_path is None : blastdb_path = BLASTDB_PATH

    match table_type.lower() : 
        case 'house' | 'h' :  
            df=_tabular_prep(table)
        case 'maf' | 'm' : 
            df=_maf_prep(table,use_xscript_for_reference=use_xscript_for_reference)
        case _ :
            raise ValueError('Unable to interpret table_type {}'.format(table_type))

    setup_hybridseqs_batch(np.unique(df.identifier.values),blastdb_path=blastdb_path)
    logger.info('    Finished setting up sequence data.')
    for x,r in df.iterrows() : 
        ui=r.identifier
        rn=r.reference
        if not os.path.exists('/tmp/{}.pickle'.format(ui)) : 
            logger.warning('Exons could not be located for {} (accession {}). Omitting.'.format(rn,ui))

    logger.info('    Generating contexts...')
    contexts=_contexts_from_dataframe(df,num_proc=num_proc)
    logger.info('    Done.')

    unique_input_aa_refs=set(df.reference.unique())
    unique_context_aa_refs={ c['AA_reference'] for c in contexts }
    if unique_input_aa_refs != unique_context_aa_refs :
        logger.warning("""The following AA mutations were lost during NT context generation:\n{}""".format(
                        ', '.join(sorted(list(unique_input_aa_refs - unique_context_aa_refs)))))

    logger.info('    Generated {} contexts for {} variants.'.format(
                len(contexts),len(unique_context_aa_refs),
                ))

    return contexts


def setup_hybridseqs_batch(uacc,blastdb_path=None) : 

    if len(uacc) == 1 : 
        necessaries=[ get_necessaries_from_acc_single(uacc[0]), ]
    else: 
        procs=_get_core_count(limit=False)
        with mp.Pool(processes=procs) as p : 
            if logger.level >= logging.INFO :
                blastdbcmd_necessaries=[ n for n in tqdm(p.imap(_acc_to_fetchable,uacc),total=len(uacc),
                                            desc='Fetching nt sequences for accessions...',
                                            bar_format='{l_bar}{bar}| [{elapsed}<{remaining}] {postfix}')
                                         ]
            else : 
                blastdbcmd_necessaries=[ n for n in p.imap(_acc_to_fetchable,uacc) ]
            #ordered, matching uacc

        blastdbcmd_necessaries=[ bn for bn in blastdbcmd_necessaries if bn is not None ]
        ntseqs=batch_blastdbcmd(blastdbcmd_necessaries,blastdb_path=blastdb_path)
        #ordered, matching uacc

        necessaries=[ 
            dict(name=uacc,acc=genome_acc,ntseq=ntseq,exons=exons,strand=strand,startcoord=winbound_left)
            for uacc,(genome_acc,(winbound_left,winbound_right),exons,strand),ntseq in 
                     zip(uacc,blastdbcmd_necessaries,ntseqs) ]

    for n in necessaries : 
        save_hs(n,'/tmp/'+n['name']+'.pickle')

    
# this line gets you the relevant coordinates of a gene under
#sufh=Entrez.read(Entrez.esummary(db='gene',id=geneid,retmode='xml'))
#sufh['DocumentSummarySet']['DocumentSummary'][0]['GenomicInfo'][0]
# is
#                       {
#                       "ChrLoc": "12",
#                       "ChrAccVer": "NC_000012.12",
#                       "ChrStart": "25250928",
#                       "ChrStop": "25205245",
#                       "ExonCount": "7"
#                    }



_complements={ 'A' : 'T' ,
 'T' : 'A',
 'C' : 'G', 
 'G' : 'C',
 'N' : 'N' }

def qrc(s) : 
    """ quick reverse complement"""
    o=''
    #for i in np.arange(len(s)-1,-1,-1) : 
    for i in range(len(s)-1,-1,-1) : 
        o+=_complements[s[i]]
    return o


def qt(s,frame=0) : 
    """quick translation"""
    o=''
    for i in range(frame,len(s)+1,3) : 
        o += decodon_chart.get(s[i:i+3],'')
    return o

def _cigar2mask(cigar) :

    mask=list()

    for n,op in cigar : 
        if op=='D' : continue
        if op=='M' : 
            mask += [True]*n
            continue
        if op == 'I' :
            mask += [False]*n

    return np.array(mask)


def varcheck(func) : 
    def checked_func(selfvar,othervar) : 
        if not hasattr(othervar,'dest_nt') :
            raise ValueError('Compared object '+repr(othervar)+' has no method `dest_nt`')
        return func(selfvar,othervar)
    return checked_func
    
    
class Variant(object) : 
    def __init__(self,name,acc,nt_start,endo_nt,dest_nt,align=False) : 
        """
        align should be "auto",True, or False
        """
        self.acc=acc
        self.name=name
        self.nt_start=nt_start
        self.endo_nt=endo_nt
        self.dest_nt=dest_nt
        if align is True or (type(align) == str and align.lower() == "auto" and len(endo_nt) != len(dest_nt)) : 
            self.alignment=_aligner.align(self.endo_nt,self.dest_nt)
        self.vlen=max([len(endo_nt),len(dest_nt)])

    def __str__(self) : 
        return '\t'.join([self.acc,str(self.nt_start),self.name,self.endo_nt,self.dest_nt])

    def __repr__(self) : 
        return str(self) ; 

    def __hash__(self) : 
        return hash(self._udef())

    @varcheck
    def __eq__(self,other) :
        return str(self.dest_nt) == str(other.dest_nt)

    @varcheck
    def __ge__(self,other) :
        if self == other  or self > other : return True
        return False

    @varcheck
    def __gt__(self,other) :
        if len(self.dest_nt) > len(other.dest_nt) : return True
        if len(self.dest_nt) < len(other.dest_nt) : return False
        return self.dest_nt > other.dest_nt

    @varcheck
    def __lt__(self,other) :
        if len(self.dest_nt) < len(other.dest_nt) : return True
        if len(self.dest_nt) > len(other.dest_nt) : return False
        return self.dest_nt > other.dest_nt

    @varcheck
    def __le__(self,other) :
        if self == other  or self < other : return True
        return False

    @varcheck
    def __ne__(self,other) :
        return not (self == other)

    def _udef(self) : 
        return (self.acc,str(self.nt_start),self.endo_nt,self.dest_nt)

    def to_dict(self) : 
        return { 'acc' : self.acc,
                 'name' : self.name,
                 'nt_start' : self.nt_start,
                 'endo_nt' : self.endo_nt,
                 'dest_nt' : self.dest_nt,
                 'vlen' : self.vlen,
                 }

    def to_series(self) : 
        return pd.Series(self.to_dict())

    def to_context(self,hs,winsize=220,nt_before=100,nt_max_after=120) : 
        # previous values were (winsize=121,nt_before=60,nt_max_after=100)

        start_in_hs=self.nt_start-nt_before-hs.ntindices[0]

        precontext_start=start_in_hs
        precontext_end=start_in_hs+nt_before
        precontext=hs.ntseq[precontext_start:precontext_end]

        postcontext_start_dest=start_in_hs+nt_before+len(self.dest_nt)
        postcontext_start_endo=start_in_hs+nt_before+len(self.endo_nt)

        postcontext_dest=hs.ntseq[postcontext_start_dest:postcontext_start_dest+nt_max_after]
        postcontext_endo=hs.ntseq[postcontext_start_endo:postcontext_start_endo+nt_max_after]

        return precontext+'('+self.endo_nt+'/'+self.dest_nt+')'+postcontext_dest
        #return ((precontext+self.endo_nt+postcontext_endo)[:winsize]
                #,(precontext+self.dest_nt+postcontext_dest)[:winsize])


class HybridSequence(object) : 
    
    def __init__(self,name,acc,ntseq,exons,strand,startcoord=0,meta=None,debug=False) : 
        
        self.name=name
        self.acc=acc
        #self.iscoding=np.vectorize(self.iscoding)
        
        self.ntseq=ntseq
        self.ntarray=np.array(list(ntseq))
        self.exons=exons
        self.strand=strand
        self.debug=debug

        startcoord=int(startcoord)

        if self.debug : print(f"{self.name} : Did copyovers.") ; sys.stdout.flush()
        
        self.ntindices=np.arange(startcoord,startcoord+len(ntseq),1)
        if self.debug : print(f"{self.name} : found ntindices.") ; sys.stdout.flush()
        #self.exonmask=self.iscoding(self.ntindices)
        self.exonmask=np.array([ (self.ntindices >= self.exons[x,0] ) & (self.ntindices <= self.exons[x,1] ) 
                         for x in range(self.exons.shape[0]) ]).any(axis=0) 

        if self.debug : print(f"{self.name} : mapped codingness.") ; sys.stdout.flush()
        if self.strand == '+' :
            self.cdindices=self.exonmask.cumsum()
        else : 
            self.cdindices=self.exonmask.sum()+1-self.exonmask.cumsum()

        if self.debug : print(f"{self.name} : found cdindices.") ; sys.stdout.flush()

        self.cdindices[~self.exonmask]=-1

        if self.debug : print(f"{self.name} : Exon mask and coding indices.") ; sys.stdout.flush()
        self.aaindices=((self.cdindices-1)//3)+1
        if self.strand == '+' : 
            self.cds=''.join(self.ntarray[self.cdindices>0])
        else :
            #self.cds=str(Seq(''.join(np.array(list(self.ntseq))[self.cdindices>0])).reverse_complement())
            self.cds=str(Seq(''.join(self.ntarray[self.exonmask])).reverse_complement())
            #self.cds=np.flip(self.ntseq[self.cdindices>0])

        if self.debug : print(f"{self.name} : Amino acid and cDNA indices.") ; sys.stdout.flush()
            
        aaseq=''
        maxcdsidx=self.cdindices.max()
        i=0 ; 
        cbox=''
        while True :
            if i >= len(self.cds) : 
                break ;
            thisnt=self.cds[i] ;
            cbox += thisnt
            
            if len(cbox) == 3 :
                thisaa=decodon_chart.get(cbox,'?')
                aaseq += thisaa
                cbox=''
            i +=1
        self.aaseq=aaseq
        if self.debug : print(f"{self.name} : Translated.") ; sys.stdout.flush()

        self.PAMs_sense=identify_PAMs_sense(self.ntseq)
        self.PAMs_antisense=identify_PAMs_antisense(self.ntseq)
        if self.debug : print(f"{self.name} : PAMs identified.") ; sys.stdout.flush()
            
    def gen_vc(self,name,nt_start,endo_nt,dest_nt) : 
        # CHROM POS ID REF ALT
        return Variant(name,self.acc,nt_start,endo_nt,dest_nt) ;

    def gen_vcs_by_aa(self,mut_pos,dest_mut,window_radius=99) : 
        """
        instead of generating a primedesign-like input, do the following:
            -generate all possible DNA sequences containing only the indicated AA mutations
                ON BOTH STRANDS
                -if so indicated, also generate same-sense mutations in in-frame codons
                 at positions 1-3,5,6 #NOTE I don't think it actually does this.
            -scan the original DNA sequences for PAM sites within PE constraints and propose
                20-nt spacers
            -for each spacer, generate extensions at all permitted RTT/PBS lengths
            -for each pegRNA (spacer/ext combo), propose ngRNAs from spacer population on
                opposite strand
            -return a container of all constructs for assessement by deepSpCas9, your own classifier, etc.
        """

        # find mask site and nucleotides at that site
        array_indices_at_site=np.argwhere(self.aaindices == mut_pos).ravel()

        if len(array_indices_at_site) == 0 : 
            logger.warning("""{} does not have array indices including {},
                             which may indicate malformed input and/or a failed
                             NCBI<->Ensembl conversion""".format(self.name,mut_pos))
            return 
            

        if self.debug: print(self.name,':',mut_pos,dest_mut,'spans',array_indices_at_site) ; sys.stdout.flush()
        #mask_site=(self.aaindices == mut_pos)
        ntis_at_site=self.ntindices[array_indices_at_site]
        nts_at_mut_pos=self.ntarray[array_indices_at_site]

        if dest_mut not in codon_chart : 
            logger.warning("""{} {} -> {} has an invalid destination mutation,
                             which indicates difficulty parsing some mutation specification.""".format(
                        self.name,mut_pos,dest_mut))
            return 
        exocodons=codon_chart[dest_mut]

        if self.strand == '-' : 
            endocodon=''.join(map(_complements.get,reversed(nts_at_mut_pos)))
            proper_exocodons=[ qrc(ec) for ec in exocodons ]
        else :
            endocodon=''.join(nts_at_mut_pos)
            proper_exocodons=exocodons
            #array_indices_at_site=array_indices_at_site

        if self.debug: print(self.name,':',mut_pos,dest_mut,'endocodon is',endocodon) ; sys.stdout.flush()
        if self.debug: print(self.name,':',mut_pos,dest_mut,'proper endocodon is',''.join([ self.ntarray[nti] for nti in array_indices_at_site ]))
        if self.debug: print(self.name,':',mut_pos,dest_mut,'exodons are',exocodons) ; sys.stdout.flush()
        if self.debug: print(self.name,':',mut_pos,dest_mut,'proper exocodons are',proper_exocodons) ; sys.stdout.flush()
        if self.debug: print(self.name,':',mut_pos,dest_mut,'following nt array indices',array_indices_at_site) ; sys.stdout.flush()

        try : 
            ntspan=slice(array_indices_at_site.min(),array_indices_at_site.max()+1)
        except BaseException as e : 
            print()
            print(self.name,':',mut_pos,dest_mut)
            print()
            raise e

        for i,ec in enumerate(proper_exocodons) : 
            if self.debug: print(self.name,':',mut_pos,dest_mut,'working on exocodon',i,ec,'<--',self.ntseq[ntspan]) ; sys.stdout.flush()

            newnta=np.array(self.ntarray)
            for saias,nt in zip(array_indices_at_site,ec) : 
                newnta[saias]=nt   

            if self.debug: print(self.name,':',mut_pos,dest_mut,'copied variant sequence and altered') ; sys.stdout.flush()

            yield ((-1,'NA'), Variant(name='_'.join([self.name,str(mut_pos),dest_mut,str(i)]),
                    acc=self.acc,
                    nt_start=ntis_at_site.min(),
                    endo_nt=''.join(self.ntseq[ntspan]),
                    dest_nt=''.join(newnta[ntspan]),
            ))
            #if self.debug: print(self.name,':',mut_pos,dest_mut,'created variant') ; sys.stdout.flush()
                        
    def simple_gen_vcs_by_aa(self,mut_pos,dest_mut,window_radius=99) : 
        """
        instead of generating a primedesign-like input, do the following:
            -generate all possible DNA sequences containing only the indicated AA mutations
                ON BOTH STRANDS
                -if so indicated, also generate same-sense mutations in in-frame codons
                 at positions 1-3,5,6
            -scan the original DNA sequences for PAM sites within PE constraints and propose
                20-nt spacers
            -for each spacer, generate extensions at all permitted RTT/PBS lengths
            -for each pegRNA (spacer/ext combo), propose ngRNAs from spacer population on
                opposite strand
            -return a container of all constructs for assessement by deepSpCas9, your own classifier, etc.

            This (legacy) version of the function does not account for the possibility of codons straddling splice sites
        """

        # find mask site and nucleotides at that site
        mask_site=(self.aaindices == mut_pos)
        ntis_at_site=self.ntindices[mask_site]


        exocodons=codon_chart[dest_mut]
        nts_at_mut_pos=self.ntarray[mask_site]

        outputs=list()

        if self.strand == '-' : 
            endocodon=''.join(map(_complements.get,reversed(nts_at_mut_pos)))
            for i,ec in enumerate(exocodons) : 
                outputs.append(
                    self.gen_vc(name='_'.join([self.name,str(mut_pos),dest_mut,str(i)]),
                                nt_start=ntis_at_site.min(),
                                endo_nt=qrc(endocodon),
                                dest_nt=qrc(ec))
                )
        else :
            endocodon=''.join(nts_at_mut_pos)
            for i,ec in enumerate(exocodons) : 
                outputs.append(
                    self.gen_vc(name='_'.join([self.name,str(mut_pos),dest_mut,str(i)]),
                                nt_start=ntis_at_site.min(),
                                endo_nt=endocodon,
                                dest_nt=ec)
                )

        return outputs

    def apply_variant(self,variant) : 

        thisntstart=self.ntindices.min()

        new_ntseq_pre           =str(self.ntseq[:variant.nt_start-thisntstart])
        new_ntseq_post          =str(self.ntseq[variant.nt_start+len(variant.endo_nt)-thisntstart:])
        new_ntseq               =new_ntseq_pre+variant.dest_nt+new_ntseq_post
        egreater                =self.exons > variant.nt_start
        new_exons               =np.array(self.exons)
        new_exons[egreater]     +=(len(variant.endo_nt)-len(variant.dest_nt))

        if variant.name.startswith(self.name) : 
            outname=variant.name
        else : 
            outname=self.name+'_'+variant.name

        alt_hs=HybridSequence(outname,self.acc,new_ntseq,new_exons,self.strand,self.ntindices.min())

        return alt_hs

    def pams_for_variant(self,variant,max_dist=100) : 
        """returns a tuple where the first item is the nucleotide number and the second is '+' or '-' to indicate the strand
            if the variant is on the top strand, the index is the first nucleotide of the PAM; 
            if it is on the bottom strand, the index is the last nucleotide of the PAM (from the top-strand reference).
            In other words, for a standard NGG pam, the 'N' is always pointed to as the index.
        """

        outpams=list()

        for x,c in enumerate(variant.endo_nt) : 
            offset=x
            if x >= len(variant.dest_nt) or variant.endo_nt[x] != variant.dest_nt[x] : 
                break

       #pams_sense_at=self.ntindices[self.PAMs_sense]
       #pams_sense=np.array(self.PAMs_sense)[ (pams_sense_at - 3 <= variant.nt_start+offset) &\
       #        (np.abs(variant.nt_start+offset - pams_sense_at) < max_dist) ]
       #pams_antisense_at=self.ntindices[self.PAMs_antisense]
       #pams_antisense=np.array(self.PAMs_antisense)[ (pams_antisense_at + 3 >= variant.nt_start+offset) &\
       #        (np.abs(variant.nt_start+offset - pams_antisense_at) < max_dist) ]

       #outpams=[ (ps,'+') for ps in pams_sense ]+[ (pa,'-') for pa in pams_antisense ]

        for pam in self.PAMs_sense : 
            pamat=self.ntindices[pam]
            if ( pamat - 3 <= variant.nt_start+offset) and np.abs(variant.nt_start+offset - pamat) < max_dist : 
                outpams.append((pam,'+'))

        for pam in self.PAMs_antisense : 
            pamat=self.ntindices[pam]
            if ( pamat + 3 >= variant.nt_start+offset) and np.abs(variant.nt_start+offset - pamat) < max_dist : 
                outpams.append((pam,'-'))

       #print(variant,len(outpams))
       #print('    ',end='')
       #print(*outpams,sep='\n    ')

        return outpams

    def pam_for_spacer(self,spacer: str,multiple=False) :

        if multiple : mres=list()
        for query,strand in zip([spacer,qrc(spacer)],['+','-']) : 

            if strand == '+' :
                idx2pam=lambda i : i+20
            else :
                idx2pam=lambda i : i-1

            for where_spacer_start in _str_find_all(self.ntseq,query) : 
                if where_spacer_start > 0 : 
                    pamloc=idx2pam(where_spacer_start)
                    if multiple :
                        mres.append((pamloc,strand))
                    else :
                        return (pamloc,strand)

        if multiple : return mres
        return (-1,'?')
        

    def permute(self,variant,pam,pam_strand,nsublimit=3,allow4=False,sub_win_limit=30) : 
        """ Design alternative variants based on near-PAM permutations guided by Li's rules"""
        #raise ValueError("Variant.permute on hold.")
        # alternative hybrid sequence
        alt_hs=self.apply_variant(variant) ; 

        # set apart identical regions
        endo_end=variant.nt_start+len(variant.endo_nt)
        either_start=variant.nt_start
        dest_end=variant.nt_start+len(variant.dest_nt)
                #viz if start is 0 and the dest_nt length is 6, this is 6
                # and works as the upper bound of non-inclusive intervals

        dlen=len(variant.dest_nt)-len(variant.endo_nt)

        left_same=alt_hs.ntindices[ alt_hs.ntindices < either_start ]
        right_same=alt_hs.ntindices[ alt_hs.ntindices >= dest_end ]

        # align the two sequences
        ga=_aligner.align(variant.endo_nt,variant.dest_nt) ;

        #TODO : this probably could be simplified working directly from the biopython aligner,
        # what is ultimately needed the locations of the intended mismatches
        # plus swalign maybe causing some segfault-like-error

        # convert cigar string describing indels
        # to mask of dest seq (describing insertions only)
        protommmask=_cigar2mask(ga.cigar)

        # refine mask to also label substitutions as False
        protoaln_ref=list()
        x=0
        for pmc in protommmask :
            if pmc : 
                protoaln_ref += variant.endo_nt[x]
                x += 1 ;
            else : 
                protoaln_ref += '-'
        aln_ref=np.array(protoaln_ref)
        mmmask_narrow=(aln_ref != np.array(list(variant.dest_nt)))

        mmmask=np.concatenate([
                np.array([False]*len(left_same)),
                mmmask_narrow,
                np.array([False]*len(right_same))])

        #proto_nt_context_dest=alt_hs.ntseq[pam-10:pam+10]
        if pam_strand == '+' : 
            if allow4 : 
                permutables=np.array([pam-3,pam-2,pam-1,pam,pam+1,pam+2] )
            else : 
                permutables=np.array([pam-3,pam-2,pam-1,pam+1,pam+2] )

        elif pam_strand == '-' : 
            if allow4 : 
                permutables=np.array([pam-2,pam-1,pam+1,pam,pam+2,pam+3])
            else : 
                permutables=np.array([pam-2,pam-1,pam+1,pam+2,pam+3])

        else : 
            raise ValueError("Strand must be '+' or '-', received "+strand)

        try : 
            sindices=np.indices(mmmask.shape)[0]
            if not any(mmmask) : 
                sindexmin=permutables.min()
                sindexmax=permutables.max()
            else : 
                    sindexmin=sindices[mmmask].min()
                    sindexmax=sindices[mmmask].max()
        except BaseException as e : 
            print()
            print(variant)
            print()
            raise e

        context_min=min([sindexmin,permutables.min()])
        context_max=max([sindexmax,permutables.max()])
        #cdcontext=alt_hs.cdindices[context_min:context_max+1]
        context_mask    =np.arange(context_min,context_max+1)
        frame=(alt_hs.cdindices-1) % 3

        sublist=list()

        #these are indices of alt_hs.ntseq,.cdindices, etc
        for ctxti in context_mask :
            i_in_ctxt=ctxti-context_min
            if alt_hs.cdindices[ctxti] == -1 :
                #sublist.append(['A','C','T','G']) ; 
                # the original intent of this block was to freely allow
                # permutation in noncoding regions
                # tbh this is probably a bad idea because the splice sites care
                # very much about the nucleotide context on either side
                sublist.append(self.ntseq[ctxti])
            else : 
                thisaai=alt_hs.aaindices[ctxti]
                thisaa=alt_hs.aaseq[thisaai-1]
                thisframe=frame[ctxti]
                if alt_hs.strand == '+' : 
                    valid_nts={ c[thisframe] for c in codon_chart[thisaa] }
                elif alt_hs.strand == '-'  : 
                    valid_nts={ qrc(c[thisframe]) for c in codon_chart[thisaa] }
                sublist.append(valid_nts)


        ctxt_mm_mask    =mmmask[context_mask]
        permutable_mask =np.isin(context_mask,permutables)
        base_dest_nta    =alt_hs.ntarray[context_mask]
        base_endo_nta   =self.ntarray[context_mask]

        if np.prod(np.array([ len(rp) for rp in sublist ],dtype=np.float64))>5e4 : 
            if len(sublist) > sub_win_limit : 
                #print('WARNING: in permuting variant',variant,'on',self.name,
                #    'a prohibitively long substitution window of length',
                #    len(sublist),'was generated. No variants will be returned for this PAM.')
                #print('WARNING: overlong sub window for',variant.name,file=sys.stderr)
                return list()
            ##FIXME
            #rpbase={ 
            #    tuple([ np.random.choice(list(rp)+[base_dest_nta[x]]*(len(sublist)*len(rp))) for x,rp in enumerate(sublist) ])
            #raw_permutations=np.array([ np.array(rp) for rp in rpbase ])
            raw_permutations=np.array([list(''.join(p)) for p in product(*sublist)])
        else : 
            raw_permutations=np.array([list(''.join(p)) for p in product(*sublist)])

        ispermissible=((raw_permutations==base_dest_nta)|(permutable_mask&~ctxt_mm_mask))
        # a nucleotide at a site is permissible if it is matched *OR* if 
        # it is permutable and NOT part of the intended mismatch

        if nsublimit > 0 :
            base_mismatches=ctxt_mm_mask.sum()
            valids= ispermissible.all(axis=1) & (~(raw_permutations==base_endo_nta).sum(axis=1)<=nsublimit)
        else : 
            valids=ispermissible.all(axis=1)

        # the new "variants" should encompass the original variant as well as PAM permutations
        hsstart=alt_hs.ntindices.min()
        permuted_variant_bound_min  =   min([context_min,either_start-hsstart])
        permuted_variant_bound_max  =   max([context_max,dest_end-hsstart])
        endo_max=permuted_variant_bound_max-dlen

        endo_guts=self.ntseq[permuted_variant_bound_min:endo_max+1]

        n_exported_variants=0
        outvariants=list()
        for valid in np.argwhere(valids).ravel() : 
            context_ins=''.join(raw_permutations[valid])
            whole_seq=alt_hs.ntseq[:context_min]+context_ins+alt_hs.ntseq[context_max+1:]
            variant_guts=whole_seq[permuted_variant_bound_min:permuted_variant_bound_max+1]

            candidate=Variant(
                            name=variant.name+'p'+pam_strand+str(pam)+'v'+str(n_exported_variants),
                            acc=variant.acc,
                            nt_start=alt_hs.ntindices[permuted_variant_bound_min],
                            endo_nt=endo_guts,
                            dest_nt=variant_guts
                            )

            if alt_hs.apply_variant(candidate).aaseq != alt_hs.aaseq :
                # this surveillance step is necessary because the above screening
                # isn't properly handling codon combinatorics
                continue

            outvariants.append(candidate)
            n_exported_variants += 1

        if n_exported_variants >= 5e4 : 
            logger.warning('Permuting {} generated {}.'.format(variant,n_exported_variants))

        return outvariants


def identify_PAMs_sense(seqstr): 
    pams=list()
    x=1
    while x != -1 :
        x=seqstr.find('GG',x)
        if x == -1 : break 
        pams.append(x-1)
        x+=1
    return pams

def identify_PAMs_antisense(seqstr): 
    pams=list()
    x=0
    while x != -1 : 
        x=seqstr.find('CC',x)
        if (x == -1) or x >= len(seqstr)-2 : break 
        pams.append(x+2)
        x+=1
    return pams

   #def identify_PAMs_sense(seqstr) :
   #    """ returns 'N' of the 'NGG' PAM """

   #    i=0
   #    pams=list()
   #    while i < len(seqstr)-3 : 
   #        if seqstr[i+1:i+3] == 'GG' :
   #            pams.append(i)
   #        i +=1

   #    #pams=[ m.start() for m in re.finditer('.GG',seqstr) ]
   #    return pams

   #def identify_PAMs_antisense(seqstr) :
   #    """ return 'N' of the 'NGG' PAM counting along the reverse complement""" 

   #    i=2
   #    pams=list()
   #    while i < len(seqstr) : 
   #        if seqstr[i-2:i] == 'CC' :
   #            pams.append(i)
   #        i +=1
   #    return pams

def _vc_minimal(vc) :
    return tuple([vc.acc,vc.nt_start,vc.endo_nt,vc.dest_nt])

def full_vc_clean(vc_container) : 
    return clean_duplicate_vcs([ fix_vc(vc) for vc in vc_container if vc.endo_nt != vc.dest_nt ])

def clean_duplicate_vcs(vc_container) : 
    vcd={ _vc_minimal(vc) : vc for vc in reversed(list(vc_container)) }
    return sorted(list(vcd.values()))

#def fix_vc(variant) : 
def fix_vc(argtup) : 
    pam,variant=argtup
    same_at_start=0
    same_at_end=0
    for x,v in enumerate(variant.endo_nt) :
        if variant.dest_nt[x] == v :
            same_at_start += 1 ; 
        else : 
            break; 

    for x,v in enumerate(reversed(variant.endo_nt)) :
        if variant.dest_nt[len(variant.dest_nt)-x-1] == v :
            same_at_end += 1 ; 
        else : 
            break; 

    return (pam,Variant(variant.name,
                  variant.acc,
                  variant.nt_start+same_at_start,
                  variant.endo_nt[same_at_start:len(variant.endo_nt)-same_at_end],
                  variant.dest_nt[same_at_start:len(variant.dest_nt)-same_at_end])
            )
                  

sr=lambda x: ''.join(list(reversed(x)))
sj=lambda l : ''.join(l)
s4j=lambda l : '   '.join(l)
nsj=lambda n,s : ''.join([s]*n)
an=lambda n,s : np.array([s]*n)
qc=lambda s : sj([ _complements.get(c) for c in s])

def vcf_to_primedesign(hs,variant,min_padding=100) : 

    to_prepend_mask=(hs.ntindices >= (variant.nt_start-min_padding)) & (hs.ntindices < variant.nt_start)
    to_append_mask =(hs.ntindices >= (variant.nt_start+len(variant.endo_nt))) & (hs.ntindices <= (variant.nt_start+len(variant.endo_nt)+min_padding))

    to_prepend=''.join(hs.ntarray[to_prepend_mask])
    to_append=''.join(hs.ntarray[to_append_mask])

    return ''.join([
            to_prepend,
            '(',
            variant.endo_nt,
            '/',
            variant.dest_nt,
            ')',
            to_append])

def map_peg_to_wts(sg,extension,wts) : 

    min_padding=30
    sgstrand='+'
    # this step is very computationally expensive for large ORFs
    Where=wts.find(sg[-20:],pam_hint)+20
    sgshift=-20
    wherepbs=wts.find(pbs)


def map_peg_to_hybridseq(hs,pam,rtt,pbs,padding=40,output_to=sys.stdout,sg_pbs_search_range=50,debug=False) : 
    # assume that RTT and PBS match the sense that they appear on the pegRNA

    Where,sgstrand=pam
    cwhere=padding

    if sgstrand == '+' : 
        window=slice(Where-padding,Where+padding)
        ctxt=hs.ntseq[window]
    else : 
        window=slice(Where-padding+1,Where+padding+1)
        ctxt=qrc(hs.ntseq[window])

    sg=ctxt[cwhere-20:cwhere]

    left_sg_padding=' '*(cwhere-len(sg))
    right_sg_padding=' '*(padding)

    ext3=sj(list(reversed(pbs)))+sj(list(reversed(rtt.lower())))
    #ext3=sj(list(reversed(qrc(pbs))))+sj(list(reversed(qrc(rtt)))).lower()
    #ext3=sj(list(reversed(pbs)))+sj(list(reversed(rtt))).lower()
    #if sgstrand == '+' : 
        #left_ext3_padding=' '*(cwhere-len(pbs)-3)
    #else : 
        #left_ext3_padding=' '*(cwhere-len(pbs)-4)
    left_ext3_padding=' '*(cwhere-len(pbs)-3)
    right_ext3_padding=' '*(padding-len(rtt)+3)


    if sgstrand == '+' : 
        aas=np.array([ hs.aaseq[x-1] if x > 0 else ' ' for x in hs.aaindices[window] ])
        cdis=hs.cdindices[window]
    else :
        aas=np.array(list(reversed([ hs.aaseq[x-1] if x > 0 else ' ' for x in hs.aaindices[window] ])))
        cdis=np.array(list(reversed(hs.cdindices[window])))

    frames=np.where(cdis>0,(cdis-1)%3,an(len(cdis),' '))
    if hs.strand == sgstrand: 
        tr=np.where(frames=='0',aas,np.where(cdis>0,an(len(aas),'→'),an(len(aas),' ')))
    else : 
        tr=np.where(frames=='0',aas,np.where(cdis>0,an(len(aas),'←'),an(len(aas),' ')))

    bottomstrand=sj(list(reversed(qrc(ctxt))))

    fs=''
    looks_good=True

    aext3=sj([left_ext3_padding,ext3,right_ext3_padding])


    for x,c in enumerate(aext3) : 
        if c == ' ' or x >= len(bottomstrand)  :
            fs +=' '
            continue
        if x == cwhere -4 :
            fs += '>' ;
            continue
        if x == cwhere - 3 and c.upper()==bottomstrand[x].upper() : 
            fs += '<' ;
            continue
        if x == cwhere - 3 and c.upper()!=bottomstrand[x].upper() : 
            fs += '⊀' ;
            continue
        if x < cwhere -4 and c.upper()!=bottomstrand[x].upper() :
            fs += '!' ;
            looks_good=False
            continue
        if x > cwhere - 3 and c.upper()!=bottomstrand[x].upper() :
            fs += '|' ;
            continue
        fs+=' '
        

    e3strand={ '+' : '-' ,'-':'+'}.get(sgstrand)
        
    print('spacer  ',sj([left_sg_padding,sg,right_sg_padding]),file=output_to)
    print(sgstrand+'       ',ctxt,file=output_to)
    print('trans.  ',sj(tr),file=output_to)
    print(e3strand+'       ',''.join(list(reversed(qrc(ctxt)))),file=output_to)
    print("3' ext. ",aext3,file=output_to)
    print('feats.  ',sj(fs),file=output_to)
    # am messing something up above

    return looks_good

    
#   def map_peg_to_hybridseq(hs,pam,rtt,pbs,min_padding=30,output_to=sys.stdout,sg_pbs_search_range=50,debug=False) : 

#       min_padding=30
#       Where,sgstrand=pam
#       # "Where" corresponds to the index of the N in the PAM
#       # this step is very computationally expensive for large ORFs

#       if sgstrand == '+' : 
#           #ctxt=hs.ntseq[Where-40:Where]
#           sg=hs.ntseq[Where-20:Where]
#           wherepbs=hs.ntseq.find(qrc(pbs),Where-sg_pbs_search_range)
#       else: 
#           #ctxt=ppp.qrc(hs.ntseq[Where-40:Where])
#           sg=qrc(hs.ntseq[Where+1:Where+21])
#           wherepbs=len(hs.ntseq)-hs.ntseq.find(qrc(pbs),len(hs.ntseq)-Where-sg_pbs_search_range)-len(pbs)
#           #wherepbs=len(hs.ntseq)-hs.ntseq.find(pbs,len(hs.ntseq)-Where-sg_pbs_search_range)-len(pbs)

#       # left bound index
#       lbi=Where-max([len(rtt),min_padding])
#       rbi=max([len(pbs),min_padding])+Where
#       lbs=str(lbi)
#       rbs=str(rbi)
#       window=slice(lbi,rbi+1)
#       sgshift=20

#       # this is now only properly working for positive-strand
#       sp_a=np.array([ c for c in nsj(Where-sgshift,' ')+sg+nsj(len(hs.ntseq)-Where,' ')])
#       #sp_a=np.array([ c for c in nsj(Where+sgshift,' ')+sg+nsj(len(hs.ntseq)-Where,' ')])
#       if sgstrand == '+' : 
#           aas=np.array([ hs.aaseq[x-1] if x > 0 else ' ' for x in hs.aaindices ])
#           cdis=hs.cdindices
#       else :
#           aas=np.array(list(reversed([ hs.aaseq[x-1] if x > 0 else ' ' for x in hs.aaindices ])))
#           cdis=np.array(list(reversed(hs.cdindices)))

#       frames=np.where(cdis>0,(cdis-1)%3,an(len(hs.cdindices),' '))

#       fs=np.cast['str'](frames)
#       if hs.strand == sgstrand: 
#           tr=np.where(frames=='0',aas,np.where(cdis>0,an(len(aas),'→'),an(len(aas),' ')))
#       else : 
#           tr=np.where(frames=='0',aas,np.where(cdis>0,an(len(aas),'←'),an(len(aas),' ')))
#           
#       e3s=nsj(wherepbs,' ')+sr(pbs.upper())+sr(rtt.lower())+nsj(len(hs.ntseq)-len(pbs)-len(rtt)-wherepbs,' ')
#       #e3s=sr(nsj(wherepbs-len(rtt),' ')+rtt.lower()+pbs.upper()+nsj(len(hs.ntseq)-len(pbs)-wherepbs,' '))
#       e3a=np.array([ x for x in e3s])

#       if sgstrand == '+' :
#           topstrand=hs.ntseq
#           bottomstrand=qc(hs.ntseq)
#       else : 
#           topstrand=qrc(hs.ntseq)
#           bottomstrand=sr(hs.ntseq)

#       fs=''
#       looks_good=True
#       for x,c in enumerate(e3a) : 
#           if c == ' ' or x >= len(bottomstrand)  :
#               fs +=' '
#               continue
#           if x == Where -4 :
#               fs += '>' ;
#               continue
#           if x == Where - 3 and c.upper()==bottomstrand[x].upper() : 
#               fs += '<' ;
#               continue
#           if x == Where - 3 and c.upper()!=bottomstrand[x].upper() : 
#               fs += '⊀' ;
#               continue
#           if x < Where -4 and c.upper()!=bottomstrand[x].upper() :
#               fs += '!' ;
#               looks_good=False
#               continue
#           # RESUME-- CXCR4 is throwing something here
#           if x > Where - 3 and c.upper()!=bottomstrand[x].upper() :
#               fs += '|' ;
#               continue
#           fs+=' '
#           

#       e3strand={ '+' : '-' ,'-':'+'}.get(sgstrand)
#           
#       print('spacer  ',sj(sp_a[window]),file=output_to)
#       print(sgstrand+'       ',sj(topstrand[window]),file=output_to)
#       print('trans.  ',sj(tr[window]),file=output_to)
#       print(e3strand+'       ',sj(bottomstrand[window]),file=output_to)
#       print("3' ext. ",sj(e3s[window]),file=output_to)
#       print('feats.  ',sj(fs[window]),file=output_to)

#       return looks_good

################################################################################
################################################################################
################################################################################
################################################################################






def _map_peg_to_hybridseq(hs,sg,rtt,pbs,min_padding=30,output_to=sys.stdout,sg_pbs_search_range=50,pam_hint=0) : 

    min_padding=30
    sgstrand='+'
    # this step is very computationally expensive for large ORFs
    Where=hs.ntseq.find(sg[-20:],pam_hint)+20
    sindices=np.indices(hs.ntarray.shape)[0]
    sgshift=-20
    #Where is the pam-side of the spacer
    if Where < 20 : 
        Where=len(hs.ntseq)-hs.ntseq.find(spkku.qrc(sg[-20:]))
        # you are going to be spacing relative to the reverse complement of the top strand
        sgshift=-20
        sgstrand='-'
        wherepbs=len(hs.ntseq)-hs.ntseq.find(pbs,len(hs.ntseq)-Where-sg_pbs_search_range)-len(pbs)
    else :
        #wherepbs is the 3' end of the pbs
        wherepbs=hs.ntseq.find(qrc(pbs),Where-sg_pbs_search_range)
    if Where < 0 : 
        print('Cannot find spacer',sg)

    lbi=Where-max([len(rtt),min_padding])
    rbi=max([len(pbs),min_padding])+Where
    lbs=str(lbi)
    rbs=str(rbi)
    window=slice(lbi,rbi+1)

    sp_a=np.array([ c for c in nsj(Where+sgshift,' ')+sg+nsj(len(hs.ntseq)-Where,' ')])
    if sgstrand == '+' : 
        aas=np.array([ hs.aaseq[x-1] if x > 0 else ' ' for x in hs.aaindices ])
        cdis=hs.cdindices
    else :
        aas=np.array(list(reversed([ hs.aaseq[x-1] if x > 0 else ' ' for x in hs.aaindices ])))
        cdis=np.array(list(reversed(hs.cdindices)))

    frames=np.where(cdis>0,(cdis-1)%3,an(len(hs.cdindices),' '))

    fs=np.asarray(frames,dtype=str)
    if hs.strand == sgstrand: 
        tr=np.where(frames=='0',aas,np.where(cdis>0,an(len(aas),'→'),an(len(aas),' ')))
    else : 
        tr=np.where(frames=='0',aas,np.where(cdis>0,an(len(aas),'←'),an(len(aas),' ')))
        
    e3s=nsj(wherepbs,' ')+sr(pbs.upper())+sr(rtt.lower())+nsj(len(hs.ntseq)-len(pbs)-len(rtt)-wherepbs,' ')
    #e3s=sr(nsj(wherepbs-len(rtt),' ')+rtt.lower()+pbs.upper()+nsj(len(hs.ntseq)-len(pbs)-wherepbs,' '))
    e3a=np.array([ x for x in e3s])

    if sgstrand == '+' :
        topstrand=hs.ntseq
        bottomstrand=qc(hs.ntseq)
    else : 
        topstrand=qrc(hs.ntseq)
        bottomstrand=sr(hs.ntseq)

    fs=''
    looks_good=True
    for x,c in enumerate(e3a) : 
        if c == ' ' or x >= len(bottomstrand)  :
            fs +=' '
            continue
        if x == Where -4 :
            fs += '>' ;
            continue
        if x == Where - 3 and c.upper()==bottomstrand[x].upper() : 
            fs += '<' ;
            continue
        if x == Where - 3 and c.upper()!=bottomstrand[x].upper() : 
            fs += '⊀' ;
            continue
        if x < Where -4 and c.upper()!=bottomstrand[x].upper() :
            fs += '!' ;
            looks_good=False
            continue
        if x > Where - 3 and c.upper()!=bottomstrand[x].upper() :
            fs += '|' ;
            continue
        fs+=' '
        

    e3strand={ '+' : '-' ,'-':'+'}.get(sgstrand)
        
    print('spacer  ',sj(sp_a[window]),file=output_to)
    print(sgstrand+'       ',sj(topstrand[window]),file=output_to)
    print('trans.  ',sj(tr[window]),file=output_to)
    print(e3strand+'       ',sj(bottomstrand[window]),file=output_to)
    print("3' ext. ",sj(e3s[window]),file=output_to)
    print('feats.  ',sj(fs[window]),file=output_to)

    return looks_good

