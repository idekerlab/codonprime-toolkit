#!/usr/bin/bash

if [ -n "$1" ] && [ "$1" == "cleanup" ] 
then 
    rm -rf ./usr 
    rm -rf ./blastdb 
    rm *.deb
    exit
fi


#NCFTP='./usr/bin/ncftp3'
#MAKEBLASTDB='./usr/bin/makeblastdb'
#BLASTDBCMD='./usr/bin/blastdbcmd'


   #if [[ -e $NCFTP && -e $MAKEBLASTDB && -e $BLASTDBCMD ]]
   #then
   #    echo "installation in-place"
   #else
   #    echo "installing.."
   #    if command -v dpkg >/dev/null 2>&1; then
   #        echo "found dpkg"
   #        INSTALLER="dpkg"
   #    elif command -v rpm >/dev/null 2>&1; then
   #        echo "found rpm"
   #        INSTALLER="rpm"
   #    else
   #        echo "Neither dpkg nor rpm is available"
   #        exit 1
   #    fi
   #    echo $INSTALLER

   #    if [[ $INSTALLER == "dpkg" ]] 
   #    then
   #        apt-get download ncbi-blast+
   #        apt-get download ncftp
   #        dpkg -x ncbi* .
   #        dpkg -x ncftp* .
   #    else 
   #        echo "Non-debian installations not implemented."
   #        exit 1
   #    fi
   #fi

curl -Of https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.gff.gz 

curl -Of https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.fna.gz 


mkdir -p blastdb
gunzip -c GRCh38_latest_genomic.fna.gz | makeblastdb -dbtype nucl -input_type fasta -taxid 9606 -parse_seqids -out blastdb/hg38 -title hg38

#curl -Of https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_clinvar.vcf.gz

#liblmdb0 libmbedcrypto7t64 libmbedtls14t64 libmbedx509-1t64 ncbi-data
