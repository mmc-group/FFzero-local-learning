"""Discover pip NVIDIA runtime libraries before importing TensorFlow.

Linux's loader reads LD_LIBRARY_PATH at process startup, so a one-time re-exec
is needed. This does not install packages, change the driver, or choose a GPU.
Run this file directly on the remote machine for diagnostics only.
"""
import glob
import os
from pathlib import Path
import site
import sys
import sysconfig


def nvidia_library_dirs():
    roots=set(site.getsitepackages())
    roots.add(site.getusersitepackages())
    roots.update(p for p in sys.path if p and Path(p).is_dir())
    roots.add(sysconfig.get_paths()['purelib'])
    found=set()
    for root in roots:
        for pattern in ['nvidia/*/lib','nvidia/*/lib64','nvidia/*/nvvm/lib64']:
            found.update(str(Path(p).resolve()) for p in glob.glob(str(Path(root)/pattern)) if Path(p).is_dir())
    return sorted(found)


def prepare_cuda_environment():
    """Restart once with the active environment's CUDA libraries on the loader path."""
    if not sys.platform.startswith('linux'):
        return
    directories=nvidia_library_dirs()
    if not directories:
        return
    previous=[p for p in os.environ.get('LD_LIBRARY_PATH','').split(':') if p]
    merged=list(dict.fromkeys(directories+previous))
    desired=':'.join(merged)
    if os.environ.get('_ONN_CUDA_LIBRARY_PATH')==desired:
        return
    env=os.environ.copy()
    env['LD_LIBRARY_PATH']=desired
    env['_ONN_CUDA_LIBRARY_PATH']=desired
    print(f'[CUDA setup] Adding {len(directories)} NVIDIA library directories from {sys.executable}',flush=True)
    os.execvpe(sys.executable,[sys.executable]+sys.argv,env)


def diagnose():
    prepare_cuda_environment()
    import ctypes
    from importlib import metadata
    print('Python:',sys.executable)
    directories=nvidia_library_dirs()
    print('NVIDIA library directories:',*directories,sep='\n  ')
    print('CUDA_VISIBLE_DEVICES:',os.environ.get('CUDA_VISIBLE_DEVICES','<unset>'))
    print('Installed NVIDIA packages:')
    for dist in sorted(metadata.distributions(),key=lambda d:d.metadata.get('Name','')):
        name=dist.metadata.get('Name','')
        if name.lower().startswith('nvidia-'):
            print(' ',name,dist.version)
    # Report the loader's exact failure, including missing transitive libraries.
    probes=[('driver',['libcuda.so.1'])]
    for stem in ['libcudart','libcublas','libcublasLt','libcufft','libcurand','libcusolver','libcusparse','libcudnn']:
        candidates=sorted({str(p) for folder in directories for p in Path(folder).glob(stem+'.so*')})
        probes.append((stem,candidates[-1:] if candidates else []))
    for name,candidates in probes:
        if not candidates:
            print('MISSING:',name);continue
        try:
            ctypes.CDLL(candidates[0],mode=ctypes.RTLD_GLOBAL)
            print('LOAD OK:',name,candidates[0])
        except OSError as exc:
            print('LOAD FAILED:',name,str(exc))
    import tensorflow as tf
    print('TensorFlow:',tf.__version__)
    print('TensorFlow build requirements:',tf.sysconfig.get_build_info())
    print('Detected GPUs:',tf.config.list_physical_devices('GPU'))


if __name__=='__main__':
    diagnose()
