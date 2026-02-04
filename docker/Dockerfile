FROM ubuntu:24.04

# Install prerequisites
RUN apt-get update && apt-get install -y \
      wget bzip2 gcc g++ gzip tar ca-certificates && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Miniconda (adjust version as needed)
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/miniconda && \
    rm /tmp/miniconda.sh && \
    /opt/miniconda/bin/conda clean -tipy

# Accept conda's TOS
RUN /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r


# Create 3.10 environment
RUN /opt/miniconda/bin/conda create -n base310 python=3.10 -y

# Activate base310 environment
RUN echo "/opt/miniconda/bin/conda activate base310" >> /home/$MAMBA_USER/.bashrc

# Add conda and ncbi blast to path
ENV PATH="/opt/miniconda/envs/base310/bin:/opt/ncbi:$PATH"

# Install BLAST+ manually into /opt/ncbi
RUN mkdir -p /opt/ncbi && \
    wget https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/ncbi-blast-2.17.0+-x64-linux.tar.gz -O /tmp/blast.tar.gz > /dev/null 2>&1 && \
    tar -xzvf /tmp/blast.tar.gz -C /tmp && \
    cp /tmp/ncbi-blast-*/bin/* /opt/ncbi

RUN rm -rf /tmp/ncbi-blast*
RUN rm -rf /tmp/blast.tar.gz


RUN mkdir /tmp/codonprime
COPY ./ /tmp/codonprime/

# Download hg38 reference genome
RUN mkdir -p /blastdb && \
    cd /blastdb && \
    wget https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.fna.gz > /dev/null 2>&1 && \
    gunzip -c GRCh38_latest_genomic.fna.gz | makeblastdb -dbtype nucl -input_type fasta -taxid 9606 -parse_seqids -out hg38 -title hg38 && \
    rm -f GRCh38_latest_genomic.fna.gz

# link over triage_model.pickle
RUN cd /blastdb && \
    ln -s /tmp/codonprime/data/triage_model.pickle triage_model.pickle

# Download gff
RUN cd /blastdb && \
    wget https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.gff.gz  > /dev/null 2>&1

RUN /opt/miniconda/envs/base310/bin/pip install /tmp/codonprime

RUN ls -l /opt/miniconda/envs/base310/bin/python && /opt/miniconda/envs/base310/bin/python --version

RUN /opt/miniconda/envs/base310/bin/python -c "from genet.predict import SpCas9; SpCas9()"

RUN ls -l /opt/miniconda/envs/base310/lib/python3.10/site-packages/genet/models

# Run package_gff.py
RUN cd /blastdb && \
    /opt/miniconda/envs/base310/bin/python /tmp/codonprime/data/package_gff.py \

RUN chmod +x /tmp/codonprime/docker/run.sh

ENTRYPOINT ["/tmp/codonprime/docker/run.sh"]
# "--data", "/blastdb", "--blastdb", "/blastdb/hg38", "--model_root_dir", "/tmp/codonprime/trained_models/exp_2025-11-20_23-00-00/train_val"
CMD ["--help"]
