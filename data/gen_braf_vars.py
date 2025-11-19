#!/bin/zsh

grep 'GENEINFO=BRAF.*sense.*ORIGIN=2'  GRCh38_latest_clinvar.vcf > BRAF_vcf.vcf
aids=( `sed 's/.*ALLELEID=\([0-9]\+\).*/^\1$/' BRAF_vcf.vcf ` )
rex=`echo $aids | tr ' ' '|'`
echo $rex

awk '$4 ~ /'${rex}'/' hgvs4variation.txt > braf_hgvs.txt

python << FIN
import pandas as pd
import sys
sys.path.append('../codonprime/'
from pypegpermuter import aa_symbol_convert

df=pd.read_csv('braf_hgvs.txt',sep='\t',
        names=['Symbol', 'GeneID', 'VariationID', 'AlleleID',
        'Type', 'Assembly', 'NucleotideExpression', 'NucleotideChange',
        'ProteinExpression', 'ProteinChange', 'UsedForNaming',
        'Submitted', 'OnRefSeqGene' ])

df=df.query('Assembly == "GRCh38"').drop_duplicates('AlleleID')
df['identifier']='BRAF_'+df.AlleleID.astype(str)

import re
df['installed']=df.ProteinChange.apply(lambda s : aa_symbol_convert.get(s[-3:],'!'))
df['site']=df.ProteinChange.apply(lambda s : int(s[5:8]))
FIN



#grexpr=( "gunzip" "-c" "hgvs4variation.txt.gz" "|" "egrep" "$aids" ) 
#
#echo $grexpr
#echo `$grexpr`

#for a in aids : 
    #awk -F'	'  '( $4 == '$a' ){ print $4 $9 }' hg
#wk -F'    ' '$4 ~ /677974|29005|2476259|53983|53982|29007|362822|362827|1052616|174177|3416672|53970|29010|174044|29006|29002|29001|965896|3416673/' hgvs4variation.txt
