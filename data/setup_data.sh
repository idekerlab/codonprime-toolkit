#!/usr/bin/bash

if [ -n "$1" ] && [ "$1" == "cleanup" ] 
then 
    rm -rf ./usr 
    rm -rf ./blastdb 
    rm *.deb
    #rm -rf enst2x.json.gz  
    #rm -rf x2enst.json.gz  
    exit
fi

curl -Of https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.gff.gz 
curl -Of https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.fna.gz 

latest_ensembl_converter_name=`curl -f https://ftp.ensembl.org/pub/current_tsv/homo_sapiens/ | sed -n '/refseq/{ s/.*"\(Homo_sapiens.*refseq.tsv.gz\)".*/\1/p}'`
curl -f https://ftp.ensembl.org/pub/current_tsv/homo_sapiens/$latest_ensembl_converter_name  | gunzip -c > ensembl_ncbi_converter_latest.tsv



mkdir -p blastdb
gunzip -c GRCh38_latest_genomic.fna.gz | makeblastdb -dbtype nucl -input_type fasta -taxid 9606 -parse_seqids -out blastdb/hg38 -title hg38

   #python << fin
   #import json
   #with open('ensembl_ncbi_converter_latest.tsv','r') as f :

   #    mrna=dict()
   #    for line in f : 
   #        fields=line.strip().split('\t')
   #        if fields[4] not in {'RefSeq_mRNA',} : continue

   #        mrna.update({ fields[1] : fields[3] })

   #rev={ v : k for k,v in mrna.items() }

   #with open('enst2x.json','w') as f : 
   #    json.dump(mrna,f)

   #with open('x2enst.json','w') as f : 
   #    json.dump(rev,f)

   #fin

   #gzip enst2x.json
   #gzip x2enst.json

#curl -Of https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_clinvar.vcf.gz

#liblmdb0 libmbedcrypto7t64 libmbedtls14t64 libmbedx509-1t64 ncbi-data
