#!/bin/bash

CURDIR=`dirname $0`
cd $CURDIR/..

dimage="idekerlab/codonprime:0.1.1"
dbargs="--data /blastdb --blastdb /blastdb/hg38 --model_root_dir /tmp/codonprime/trained_models/exp_2025-11-20_23-00-00/train_val"

docker run --rm -v `pwd`:`pwd` ${dimage} direct -i KRAS -s 12 -n V ${dbargs} --output `pwd`/run1
docker run --rm -v `pwd`:`pwd` ${dimage} direct -i 3845 -s 12 -n V ${dbargs} --output `pwd`/run2
docker run --rm -v `pwd`:`pwd` ${dimage} direct -i NM_004985 -s 12 ${dbargs} -n V --output `pwd`/run3
docker run --rm -v `pwd`:`pwd` ${dimage} direct -i NP_004976 -s 12 ${dbargs} -n V --output `pwd`/run4
docker run --rm -v `pwd`:`pwd` ${dimage} tabular `pwd`/data/demo.txt ${dbargs} --output `pwd`/run5
docker run --rm -v `pwd`:`pwd` ${dimage} tabular `pwd`/data/demo_braf.txt ${dbargs} --output `pwd`/run6
docker run --rm -v `pwd`:`pwd` ${dimage} maf `pwd`/data/q10.maf ${dbargs} --output `pwd`/run7
docker run --rm -v `pwd`:`pwd` ${dimage} direct -i KRAS -s 12 -n V ${dbargs} --blastdb remote --output `pwd`/run8
docker run --rm -v `pwd`:`pwd` ${dimage} direct -i 3845 -s 12 -n V ${dbargs} --blastdb remote --output `pwd`/run9
docker run --rm -v `pwd`:`pwd` ${dimage} direct -i NM_004985 -s 12 -n V ${dbargs} --blastdb remote --output `pwd`/run10
docker run --rm -v `pwd`:`pwd` ${dimage} direct -i NP_004976 -s 12 -n V ${dbargs} --blastdb remote --output `pwd`/run11
docker run --rm -v `pwd`:`pwd` ${dimage} cosmic COSV55497419 ${dbargs} --output `pwd`/run12
docker run --rm -v `pwd`:`pwd` ${dimage} clinvar 'NM_000410.4(HFE):c.845G>A (p.Cys282Tyr)' ${dbargs} --output `pwd`/run13
docker run --rm -v `pwd`:`pwd` ${dimage} clinvar 9 ${dbargs} --output `pwd`/run14
docker run --rm -v `pwd`:`pwd` ${dimage} clinvar 'VCV000000009.137' ${dbargs} --output `pwd`/run15
cd $CURDIR
