FROM ubuntu:24.04

# Install prerequisites
RUN apt-get update && apt-get install -y \
      wget bzip2 gcc gzip tar ca-certificates && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Miniconda (adjust version as needed)
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/miniconda && \
    rm /tmp/miniconda.sh && \
    /opt/miniconda/bin/conda clean -tipy

# Add conda and ncbi blast to path
ENV PATH="/opt/miniconda/bin:/opt/ncbi:$PATH"

# Install BLAST+ manually into /opt/ncbi
RUN mkdir -p /opt/ncbi && \
    wget https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/ncbi-blast-2.17.0+-x64-linux.tar.gz -O /tmp/blast.tar.gz && \
    tar -xzvf /tmp/blast.tar.gz -C /tmp && \
    cp /tmp/ncbi-blast-*/bin/* /opt/ncbi

RUN rm -rf /tmp/ncbi-blast*
RUN rm -rf /tmp/blast.tar.gz

# Download hg38 reference genome
RUN mkdir -p /blastdb && \
    cd /blastdb && \
    wget https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.fna.gz && \
    gunzip -c GRCh38_latest_genomic.fna.gz | makeblastdb -dbtype nucl -input_type fasta -taxid 9606 -parse_seqids -out hg38 -title hg38 && \
    rm -f GRCh38_latest_genomic.fna.gz


RUN mkdir /tmp/codonprime
COPY ./ /tmp/codonprime/


RUN /opt/miniconda/bin/pip install /tmp/codonprime

USER root
RUN rm -rf /tmp/codonprime
USER $MAMBA_USER

ENTRYPOINT ["/bin/echo"]
CMD ["Hello World"]
# ENTRYPOINT ["/opt/miniconda/bin/pip/codonprime-cli.py"]
# CMD ["--help"]
