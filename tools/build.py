#!/usr/bin/env python3
'''
Build all-in-one executable using pyinstaller.

Part of Sturddle Chess 2
Copyright (c) 2023 - 2026 Cristian Vlasceanu.
'''
#
# SUPERSEDED by tools/native-bundle/build.py
#
import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

BOOK = 'book.bin'
OUT_DIR = 'dist'
WEIGHTS = 'weights.bin'

ROOT = Path(__file__).resolve().parent.parent
VENV_DIR = ROOT / 'build_venv'
REQUIREMENTS = ROOT / 'requirements.txt'

def find_editbin():
    """Find editbin using distutils MSVC detection"""
    try:
        from setuptools._distutils._msvccompiler import MSVCCompiler
    except:
        # setuptools >= 80
        from setuptools._distutils._msvccompiler import MSVCCompiler

    # Create MSVC compiler instance to get environment
    compiler = MSVCCompiler()
    compiler.initialize()

    # Get the compiler executable path
    if hasattr(compiler, 'cc') and compiler.cc:
        cl_exe = compiler.cc
        # print(f"Found compiler: {cl_exe}")

        # editbin should be in the same directory as cl.exe
        compiler_dir = os.path.dirname(cl_exe)
        editbin_path = os.path.join(compiler_dir, 'editbin.exe')

        if os.path.exists(editbin_path):
            return editbin_path

    raise RuntimeError('Could not locate editbin')

def delete_file_or_dir(path):
    paths = glob.glob(path)
    for p in paths:
        if os.path.exists(p):
            if os.path.isfile(p):
                os.remove(p)
            else:
                shutil.rmtree(p)

def delete(list):
    for path in list:
        delete_file_or_dir(path)

def is_windows():
    return os.name == 'nt' or sys.platform in ['win32', 'cygwin']

def run_cmd(command):
    '''Run a shell command (string) via os.system. Use run_args() for path-safe argv invocation.'''
    print(command)
    return os.system(command)


def run_args(argv):
    '''Run a subprocess with explicit argv list. Returns exit code (0 == success).'''
    print(' '.join(str(a) for a in argv))
    return subprocess.call([str(a) for a in argv])


def _venv_python(venv_dir):
    if is_windows():
        return venv_dir / 'Scripts' / 'python.exe'
    return venv_dir / 'bin' / 'python'


def _pip(python, *args):
    env = {**os.environ, 'PYTHONUNBUFFERED': '1'}
    subprocess.run([str(python), '-m', 'pip', 'install', *args], check=True, env=env)


def _ensure_venv(clean):
    '''Create build_venv/ if missing (or if clean); install requirements + pyinstaller. Returns venv python path.'''
    if clean and VENV_DIR.exists():
        print(f'Removing {VENV_DIR} ...')
        shutil.rmtree(VENV_DIR)

    fresh = not VENV_DIR.exists()
    if fresh:
        print(f'Creating venv at {VENV_DIR} ...')
        sys.stdout.flush()
        subprocess.run(
            [sys.executable, '-m', 'venv', str(VENV_DIR)],
            check=True,
            env={**os.environ, 'PYTHONUNBUFFERED': '1'},
        )

    python = _venv_python(VENV_DIR)
    if not python.exists():
        raise RuntimeError(f'venv python not found at {python}')

    print('--- upgrading pip ---')
    _pip(python, '--upgrade', 'pip')

    print('--- installing requirements ---')
    _pip(python, '-r', str(REQUIREMENTS))

    print('--- installing pyinstaller ---')
    _pip(python, 'pyinstaller')

    return python


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='build all-in-one executable')
    parser.add_argument('-a', '--arch', help='Build only the specified architecture')  # and the generic module
    parser.add_argument('-n', '--name', default='sturddle', help='Executable base name (default: "sturddle")')
    parser.add_argument('-v', '--venv', help='Path to a pre-existing venv to use (skips build_venv/)')
    parser.add_argument('--clean-venv', action='store_true', help='Delete and recreate build_venv/ before building')
    parser.add_argument('--native-uci', dest='native_uci', action='store_true', default=True)
    parser.add_argument('--no-native-uci', dest='native_uci', action='store_false')

    args = parser.parse_args()

    os.environ['NATIVE_UCI'] = '1' if args.native_uci else '0'

    if args.venv:
        venv_python = _venv_python(Path(args.venv))
        if not venv_python.exists():
            print(f'venv python not found at {venv_python}')
            sys.exit(-1)
    else:
        venv_python = _ensure_venv(clean=args.clean_venv)

    mods = '*.pyd' if is_windows() else '*.so'
    editbin = find_editbin() if is_windows() else None
    cl_exe = os.environ.get('CL_EXE', '')

    delete(['*.spec', 'build', mods]) # cleanup

    ARCHS = [''] # default

    if args.arch:
        ARCHS = [args.arch, '']
    elif args.native_uci:
        if platform.machine() in ['x86_64', 'AMD64']:
            ARCHS = ['AVX512', 'AVX512_BF16', 'AVX2', 'AVX2_VNNI', 'AVX', '']
        elif platform.machine() == 'aarch64':
            ARCHS = ['ARMv8_2', '']

    for arch in ARCHS:
        delete(['uci.cpp', '__init__.cpp']) # force re-cythonize
        print('*********************************************************')
        print(f'Building {arch if arch else "generic"} module')
        print('*********************************************************')

        arch_flags = '-DUSE_MAGIC_BITS'
        if is_windows() and 'clang-cl.exe' not in cl_exe.lower():
            if arch:
                if arch.endswith('_VNNI') or arch.endswith('_BF16'):
                    print('Skipping. Compiler is NOT clang!')
                    continue
                arch_flags = f'/arch:{arch}'
        # otherwise assume Clang or GCC on POSIX
        elif arch == 'AVX':
            arch_flags = '-DUSE_MAGIC_BITS -march=corei7-avx -mtune=corei7-avx'  # sandybridge
        elif arch == 'AVX2':
            arch_flags = '-march=core-avx2 -mtune=znver3'  # optimize for AMD Zen3
        elif arch == 'AVX2_VNNI':
            arch_flags = '-march=alderlake -mtune=raptorlake'
        elif arch == 'AVX512_BF16':
            arch_flags = '-march=cooperlake -mtune=znver4'
        elif arch == 'AVX512':
            arch_flags = '-march=skylake-avx512 -mtune=skylake-avx512'
        elif arch == 'ARMv8_2':
            arch_flags = '-DUSE_MAGIC_BITS -march=armv8.2-a+fp16+dotprod'

        os.environ['CXXFLAGS'] = f'{arch_flags} -DSHARED_WEIGHTS'

        arch = arch.lower()
        os.environ['TARGET'] = f'chess_engine_{arch}' if arch else 'chess_engine'

        if run_args([venv_python, 'setup.py', 'clean', '--all']) \
           or run_args([venv_python, 'setup.py', 'build_ext', '--inplace']):
            print('Build failed.')
            sys.exit(-1)

    # Use the venv's pyinstaller (also works when --venv was supplied).
    installer = str(venv_python.parent / 'pyinstaller')

    # PyInstaller arguments:
    script = 'main.py' if args.native_uci else 'sturddle.py'

    libs = [ f'--add-binary={mods}{os.path.pathsep}.' ]

    if args.native_uci:
        for libcxx in [
            '/usr/lib/llvm-15/lib/libc++.1.so',
            '/usr/lib/llvm-15/lib/libc++abi.1.so',
            '/usr/local/opt/llvm/lib/c++/libc++.1.dylib',
            '/usr/local/opt/llvm/lib/c++/libc++abi.1.dylib'
        ]:
            if os.path.exists(libcxx):
                libs.append(f'--add-binary={libcxx}{os.path.pathsep}.')

    data_args = [
        f'--add-data={BOOK}{os.path.pathsep}.',
        f'--add-data={WEIGHTS}{os.path.pathsep}.',
    ]

    exclude_modules = [
        'setuptools', 'setuptools._vendor', 'setuptools._distutils', 'jaraco',
        'pkg_resources', 'distutils', 'wheel', 'packaging._vendor',
        'importlib_metadata', 'more_itertools', 'platformdirs', 'tomli', 'zipp',
        'cython', 'Cython', 'pyinstaller', 'altgraph', 'pefile', 'pywin32_ctypes',
        'email', 'http', 'https', 'ftplib', 'ssl', 'socketserver',
        'smtplib', 'poplib', 'imaplib', 'nntplib', 'telnetlib',
        'doctest', 'test',
        'xmlrpc', 'tarfile', 'gzip', 'bz2', 'lzma',
        'webbrowser', 'cgi', 'wsgiref', 'html',
        'pydoc', 'help',
        'netrc', 'mailbox',
        '_ssl', 'libssl', 'libcrypto',
        '_hashlib', 'hashlib',
    ]

    exclude_args = [f'--exclude-module={mod}' for mod in exclude_modules]

    # run PyInstaller
    py_installer_argv = [
        installer, script,
        '-p', '.',
        '--onefile',
        '--distpath', OUT_DIR,
        *libs,
        *data_args,
        *exclude_args,
        '--icon', 'chess.ico',
    ]
    if is_windows():
        # --hide-console appears to be problematic on Windows 10.
        # https://learn.microsoft.com/en-us/windows/console/console-allocation-policy
        py_installer_argv += ['--manifest', 'manifest.xml']

    if run_args(py_installer_argv):
        print('pyinstaller failed')
        sys.exit(-2)

    # Query the engine we just built (via venv python) for its version.
    version_str = subprocess.check_output(
        [str(venv_python), '-c',
         "import sys; sys.path.insert(0, '.'); import chess_engine; print('.'.join(chess_engine.__build__[:3]))"],
        cwd=str(ROOT),
    ).decode().strip()

    MAIN = os.path.join(OUT_DIR, 'main' if args.native_uci else 'sturddle')
    NAME = f'{args.name}-{version_str}'
    NAME = os.path.join(OUT_DIR, NAME)
    if is_windows():
        MAIN += '.exe'
        NAME += '.exe'
        # Configure 32M stack
        if run_args([editbin, '/STACK:33554432', MAIN]):
            print('failed to set stack size')
            sys.exit(-2)
    else:
        NAME += f'-{platform.system()}-{platform.machine()}'

    DGST = f'{NAME}-sha256.txt'

    while True:
        try:
            print(f'rename {MAIN} as {NAME}')
            os.replace(MAIN, NAME)
            run_cmd(f'openssl dgst -r -out {DGST} -sha256 {NAME}')
            break
        except Exception as e:
            print(e)
            os.unlink(NAME)
