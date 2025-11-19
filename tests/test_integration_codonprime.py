#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Integration Tests for `codonprime` package."""

import os

import unittest
# from codonprime import codonprime_cli


SKIP_REASON = 'CODONPRIME_INTEGRATION_TEST ' \
              'environment variable not set, cannot run integration ' \
              'tests'

@unittest.skipUnless(os.getenv('CODONPRIME_INTEGRATION_TEST') is not None, SKIP_REASON)
class TestIntegrationCodonprime(unittest.TestCase):
    """Tests for `codonprime` package."""

    def setUp(self):
        """Set up test fixtures, if any."""

    def tearDown(self):
        """Tear down test fixtures, if any."""

    def test_something(self):
        """Tests parse arguments"""
        self.assertEqual(1, 1)
