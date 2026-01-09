# -*- coding: utf-8 -*-

"""Top-level package for CodonPrime."""

__author__ = 'Xiaoyu Zhao, Marcus Kelly'
__email__ = 'xiz140@ucsd.edu, m3kelly@ucsd.edu'
__version__ = '0.1.1'
__repo_url__ = 'https://github.com/idekerlab/codonprime'
__description__ = 'CodonPrime'
__computation_name__ = 'CodonPrime transformer model and pegRNA design'
__created__ = "2025-11-21"

import logging
logging.basicConfig(
        format='%(asctime)s %(processName)s %(levelname)s %(message)s',
        encoding='utf-8',
        )
logger=logging.getLogger(__name__)
logger.setLevel(logging.INFO)
MAX_NUM_CORES=6

import multiprocessing as mp
import os
def _get_core_count(limit=False) -> int:
    """
    Get number of accessible cores up to MAX_NUM_CORES

    :return: Number of accessible cpu cores up to MAX_NUM_CORES
    :rtype: int
    """
    cpu_count = 0
    try:
        # NOTE: only available on some Unix platforms
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_count = os.cpu_count()
        if not isinstance(cpu_count, int):
            cpu_count = MAX_NUM_CORES
    if limit :
        return min(cpu_count, MAX_NUM_CORES)
    return max(1,cpu_count-1)

from tqdm.auto import tqdm



