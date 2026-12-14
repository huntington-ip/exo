#!/usr/bin/env python3
"""Fix Xcode ld-27106.1 odd-nindirectsyms Mach-O __LINKEDIT string-pool alignment bug."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

MH_MAGIC_64 = 0xFEEDFACF
LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x2
LC_CODE_SIGNATURE = 0x1D
PAGE_SIZE = 0x4000


def fix_macho(path: Path) -> bool:
    data = bytearray(path.read_bytes())
    magic, _cpu, _sub, _ft, ncmds, _szcmds, _flags, _res = struct.unpack_from(
        "<8I", data, 0
    )
    if magic != MH_MAGIC_64:
        print(f"Skipping {path}: not 64-bit Mach-O")
        return False

    off = 32
    symtab_pos = None
    linkedit_pos = None
    codesig_pos = None

    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<2I", data, off)
        if cmd == LC_SYMTAB:
            symtab_pos = off
        elif cmd == LC_SEGMENT_64:
            segname = data[off + 8 : off + 24].split(b"\x00", 1)[0]
            if segname == b"__LINKEDIT":
                linkedit_pos = off
        elif cmd == LC_CODE_SIGNATURE:
            codesig_pos = off
        off += cmdsize

    if symtab_pos is None or linkedit_pos is None:
        print(f"Skipping {path}: missing LC_SYMTAB or __LINKEDIT")
        return False

    symoff, nsyms, stroff, strsize = struct.unpack_from("<4I", data, symtab_pos + 8)
    if stroff % 8 == 0:
        print(f"Already aligned: {path} (stroff={stroff})")
        return False

    pad = 8 - (stroff % 8)
    str_end = stroff + strsize
    str_bytes = bytes(data[stroff:str_end])

    if codesig_pos is not None:
        sig_off, sig_size = struct.unpack_from("<2I", data, codesig_pos + 8)
    else:
        sig_off, sig_size = len(data), 0

    gap = sig_off - str_end
    if gap >= pad:
        data[stroff : stroff + pad] = b"\x00" * pad
        data[stroff + pad : str_end + pad] = str_bytes
        if gap > pad:
            data[str_end + pad : sig_off] = b"\x00" * (gap - pad)
        struct.pack_into("<I", data, symtab_pos + 16, stroff + pad)
        out = bytes(data)
    else:
        new_stroff = stroff + pad
        new_str_end = new_stroff + strsize
        new_sig_off = (new_str_end + 15) & ~15
        tail_pad = new_sig_off - new_str_end
        out = bytearray(data[:stroff])
        out.extend(b"\x00" * pad)
        out.extend(str_bytes)
        out.extend(b"\x00" * tail_pad)
        if codesig_pos is not None:
            out.extend(data[sig_off:])
            struct.pack_into("<I", out, codesig_pos + 8, new_sig_off)
        struct.pack_into("<I", out, symtab_pos + 16, new_stroff)
        _vmaddr, _vmsize, le_fileoff, _le_filesize = struct.unpack_from(
            "<4Q", out, linkedit_pos + 24
        )
        new_le_filesize = len(out) - le_fileoff
        new_le_vmsize = (new_le_filesize + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
        struct.pack_into("<Q", out, linkedit_pos + 32, new_le_vmsize)
        struct.pack_into("<Q", out, linkedit_pos + 48, new_le_filesize)
        out = bytes(out)

    tmp = path.with_name(path.name + ".aligned.new")
    tmp.write_bytes(out)
    os.chmod(tmp, path.stat().st_mode)
    subprocess.run(["codesign", "--force", "--sign", "-", str(tmp)], check=True)
    path.unlink()
    tmp.rename(path)
    print(f"Fixed & signed {path}: stroff {stroff} -> {stroff + pad} (gap={gap})")
    return True


def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path-to-so-or-dylib> [...]", file=sys.stderr)
        sys.exit(2)
    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.exists():
            print(f"Not found: {p}", file=sys.stderr)
            sys.exit(1)
        fix_macho(p)


if __name__ == "__main__":
    main()

