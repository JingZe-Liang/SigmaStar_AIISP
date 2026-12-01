from pathlib import Path
import os
def acquire_lock(path):
 f=Path(path).open('a+b');f.write(b'0');f.flush();f.seek(0)
 if os.name=='nt':
  import msvcrt
  msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 else:
  import fcntl
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return f
