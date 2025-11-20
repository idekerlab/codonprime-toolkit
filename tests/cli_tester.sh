ntests=`wc -l cli_tests.txt| cut -d' ' -f1`

for (( i=1; i < ${ntests}; i++))  ;
do
    command=`sed -n ${i}p`
    eval $command
    if [ ! $? ]
    then
        echo "FAILURE FOR"
        echo $command
        exit 1
    else 
        echo "SUCCESS FOR"
        echo $command
        exit 1
    fi

done
