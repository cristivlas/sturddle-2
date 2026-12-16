#!/usr/bin/env python3

# SUPERSEDED by main.py, main_native.cpp (predates -DNATIVE_UCI)

# import everything for the benefit of pyinstaller
import argparse
import importlib
import logging
import math
import os
import sysconfig
import time

import chess
import chess.pgn
import chess.polyglot

#try:
#    import cpufeature
#except:
#    pass
import psutil

import armcpu
import uci
import worker

if __name__ == '__main__':
    uci.main()
