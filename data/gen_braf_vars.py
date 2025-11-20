import pandas as pd
from subprocess import run
import sys
from codonprime.pypegpermuter import aa_symbol_convert,load_converter,_versionless
sym2mane=load_converter('sym2mane')

with open('BRAF_vcf.vcf','w') as f : 
    run(['grep','GENEINFO=BRAF.*sense.*ORIGIN=2','GRCh38_latest_clinvar.vcf'],stdout=f)

vcf=pd.read_csv('BRAF_vcf.vcf',names=['CHROM','POS','ID','REF','ALT','QUAL','FILTER','INFO'],sep='\t')
vids=[ '^'+v+'$' for v in vcf.ID.astype(str).unique() ]
with open('braf_hgvs.txt','w') as f : 
    cmd=run(['awk','$3 ~ /'+'|'.join(vids)+'/','hgvs4variation.txt'],stdout=f)

hgvs=pd.read_csv('braf_hgvs.txt',sep='\t',
        names=['Symbol', 'GeneID', 'VariationID', 'AlleleID',
        'Type', 'Assembly', 'NucleotideExpression', 'NucleotideChange',
        'ProteinExpression', 'ProteinChange', 'UsedForNaming',
        'Submitted', 'OnRefSeqGene' ])

#hgvs=hgvs.query('Assembly == "GRCh38"').drop_duplicates('AlleleID')
mane=_versionless(sym2mane['BRAF'])
hgvs=hgvs[ hgvs.ProteinExpression.str.contains(mane) ].drop_duplicates('VariationID')
hgvs['identifier']=mane
hgvs['name']='BRAF_'+hgvs.VariationID.astype(str)
hgvs['installed']=hgvs.ProteinChange.apply(lambda s : aa_symbol_convert.get(s[-3:],'!'))
hgvs['site']=hgvs.ProteinChange.apply(lambda s : int(s[5:-3]))
hgvs['nt_original']=hgvs.VariationID.map(vcf.set_index('ID').REF.to_dict())
hgvs['nt_installed']=hgvs.VariationID.map(vcf.set_index('ID').ALT.to_dict())

hgvs[['identifier','installed','site','name','nt_original','nt_installed']].to_csv('demo_braf.txt',sep='\t')


#grexpr=( "gunzip" "-c" "hgvs4variation.txt.gz" "|" "egrep" "$aids" ) 
#
#echo $grexpr
#echo `$grexpr`

#for a in aids : 
    #awk -F'	'  '( $4 == '$a' ){ print $4 $9 }' hg
#wk -F'    ' '$4 ~ /677974|29005|2476259|53983|53982|29007|362822|362827|1052616|174177|3416672|53970|29010|174044|29006|29002|29001|965896|3416673/' hgvs4variation.txt
