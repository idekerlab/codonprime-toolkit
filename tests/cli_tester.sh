if [ -z $1 ]
then
    startat=1
else
    startat=$1
fi


ntests=`wc -l cli_tests.txt| cut -d' ' -f1`

for (( i=${startat} ; i <= ${ntests}; i++))  ;
do
    rm -rf output
    echo $i"/"$ntests
    command=`sed -n ${i}p cli_tests.txt`
    echo $command
    eval $command

    laststatus=$?

    if [ ${laststatus} -ne 0 ]
    then
        echo "FAILURE FOR"
        echo $command
        exit 1
    else 
        echo "SUCCESS"
        echo
    fi
done
