
import os
import gzip
import shutil
import subprocess
from tqdm import tqdm
import requests
import logging



logger = logging.getLogger(__name__)


class CreateBlastDatabase(object):
    """
        Creates Blast database
    """

    BLASTDB_DIRNAME = 'blastdb'
    MAKEBLAST_DB = 'makeblastdb'

    def __init__(self, output_dir='data',
                 blastbinarydir=None,):
        """
        Constructor
        """
        self._output_dir = os.path.abspath(output_dir)
        self._blastbinarydir = blastbinarydir

    def _get_makeblastdb_binary(self):
        """
        Gets makeblastdb binary path
        """
        if self._blastbinarydir is None:
            return CreateBlastDatabase.MAKEBLAST_DB
        return os.path.join(self._blastbinarydir,
                            CreateBlastDatabase.MAKEBLAST_DB)

    def _download_file(self, downloadtuple):
        """
        Downloads file pointed to by 'download_url' to
        'destfile'

        .. note::

            Default download function used by :py:class:`~MultiProcessImageDownloader`

        :param downloadtuple: `(download link, dest file path)`
        :type downloadtuple: tuple
        :return: None upon success otherwise:
                 `(requests status code, text from request, downloadtuple)`
        :rtype: tuple
        """
        logger.debug('Downloading ' + downloadtuple[0] + ' to ' + downloadtuple[1])
        try:

            with requests.get(downloadtuple[0], stream=True) as r:
                if r.status_code != 200:
                    return r.status_code, r.text, downloadtuple
                total_size_in_bytes = int(r.headers.get('content-length', 0))
                progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True, desc=downloadtuple[0])

                with open(downloadtuple[1], 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk:  # filter out keep-alive new chunks
                            f.write(chunk)
                            progress_bar.update(len(chunk))
                progress_bar.close()

            return None
        except requests.exceptions.HTTPError as e:
            return -1, str(e), downloadtuple
        except requests.exceptions.ConnectionError as e:
            return -2, str(e), downloadtuple
        except requests.exceptions.Timeout as e:
            return -3, str(e), downloadtuple
        except requests.exceptions.RequestException as e:
            return -4, str(e), downloadtuple
        except Exception as e:
            return -5, str(e), downloadtuple

    def _makeblastdb(self, gzip_input_file):
        """
        Streams a gzipped FASTA file to the makeblastdb command's standard input.

        Args:
            gzip_input_file (str): Path to the input .fasta.gz file.
        """
        # Ensure the output directory exists
        output_dir = os.path.join(self._output_dir,
                                  CreateBlastDatabase.BLASTDB_DIRNAME)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logger.debug(f"Created directory: {output_dir}")

        # The command to run
        command_to_run = [
            self._get_makeblastdb_binary(),
            '-dbtype', 'nucl',
            '-input_type', 'fasta',
            '-taxid', '9606',
            '-parse_seqids',
            '-out', os.path.join(output_dir, 'hg38'),
            '-title', 'hg38',
            '-in', '/dev/stdin'  # Tell makeblastdb to read from standard input
        ]

        logger.debug(f"Running command: {' '.join(command_to_run)}")

        # Start the subprocess
        process = subprocess.Popen(command_to_run, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)

        # Stream the decompressed gzip content to the subprocess stdin
        with gzip.open(gzip_input_file, 'rb') as f_in:
            logger.debug(f"Streaming data from {gzip_input_file} to makeblastdb...")
            try:
                shutil.copyfileobj(f_in, process.stdin)
            except BrokenPipeError as bpe:
                # Handle cases where the subprocess might exit early
                logger.error("Broken pipe: subprocess likely "
                             "exited unexpectedly: " + str(bpe))

        # Close stdin to signal end-of-file (EOF)
        if process.stdin:
            process.stdin.close()
            logger.debug("Finished streaming data. Waiting for process to complete...")

        # Wait for the process to finish and get output/errors
        stdout, stderr = process.communicate()

        if process.returncode == 0:
            logger.debug("Command executed successfully.")
            logger.debug("STDOUT:", stdout.decode())
        else:
            logger.error("Command failed.")
            logger.error("STDERR:", stderr.decode())

        return process.returncode



