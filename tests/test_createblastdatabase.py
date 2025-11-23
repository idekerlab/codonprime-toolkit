#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for CreateBlastDatabase """

import os
import tempfile
import shutil
import unittest
from codonprime.createblastdb import CreateBlastDatabase


class TestCreateBlastDatabase(unittest.TestCase):
    """Tests for CreateBlastDatabase"""

    def setUp(self):
        """Set up test fixtures, if any."""

    def tearDown(self):
        """Tear down test fixtures, if any."""

    def _write_fake_makeblastdb(self, filepath,
                                stderr_output=None,
                                stdout_output=None,
                                exitcode=0):
        with open(filepath, 'w') as f:
            f.write('#!/usr/bin/env python\n\n')
            f.write('import sys\n')
            if stdout_output is not None:
                f.write('sys.stdout.write("' + stdout_output + '")\n')
                f.write('sys.stdout.flush()\n')

            if stderr_output is not None:
                f.write('sys.stderr.write("' + stderr_output + '")\n')
                f.write('sys.stderr.flush()\n')

            f.write('sys.exit(' + str(exitcode) + ')\n')

        os.chmod(filepath, 0o755)

    def test_constructor(self):
        db = CreateBlastDatabase()
        self.assertIsNotNone(db)

    def test_get_makeblastdb_binary_none_passed_in(self):
        db = CreateBlastDatabase()
        self.assertEqual('makeblastdb', db._get_makeblastdb_binary())

    def test_get_makeblastdb_binary(self):
        db = CreateBlastDatabase(blastbinarydir='/foo')
        self.assertEqual('/foo/makeblastdb', db._get_makeblastdb_binary())

    def test_makeblastdb_invalid_gzip_file(self):
        temp_dir = tempfile.mkdtemp()

        fakemakeblastdb = os.path.join(temp_dir, 'makeblastdb')
        self._write_fake_makeblastdb(fakemakeblastdb)
        try:
            db = CreateBlastDatabase(output_dir=temp_dir,
                                     blastbinarydir=temp_dir)
            db._makeblastdb(os.path.join(temp_dir, 'doesnotexist'))
            self.fail('Expected FileNotFoundError')
        except FileNotFoundError as e:
            self.assertTrue('No such file' in str(e))
        finally:
            shutil.rmtree(temp_dir)

