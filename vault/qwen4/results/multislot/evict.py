#!/usr/bin/env python3
"""Drop the page cache of the model files (clean pages, unprivileged), to test what a server does when its mapped
model pages are no longer in memory."""
import os, glob, subprocess
for f in sorted(glob.glob("$MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/*.gguf")):
    fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
print(subprocess.run("fincore $MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/*.gguf | awk '{print $1}' | tail -2 | tr '\\n' ' '", shell=True, capture_output=True, text=True).stdout)
