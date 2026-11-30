#!/usr/bin/env python3
"""Dump GGUF metadata and tensor table (works on partially downloaded files).

  python3 scripts/gguf_inspect.py model.gguf [--tensors]
"""
import struct
import sys

TYPES = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32", 7: "bool",
         8: "str", 9: "arr", 10: "u64", 11: "i64", 12: "f64"}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
       11: "<q", 12: "<d"}
GGML = {0: "F32", 1: "F16", 8: "Q8_0", 14: "Q6_K", 36: "I2_S", 38: "TL1", 39: "TL2"}


class R:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def s(self):
        return self.f.read(self.u64()).decode("utf-8", "replace")

    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u32(), self.u64()
            items = [self.val(et) for _ in range(n)]
            return items
        fmt = FMT[t]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]


def main():
    path = sys.argv[1]
    with open(path, "rb") as f:
        r = R(f)
        assert f.read(4) == b"GGUF", "not a GGUF file"
        ver, nt, nkv = r.u32(), r.u64(), r.u64()
        print(f"GGUF v{ver}: {nt} tensors, {nkv} kv")
        for _ in range(nkv):
            k = r.s()
            t = r.u32()
            v = r.val(t)
            if isinstance(v, list):
                show = f"[{len(v)}] " + repr(v[:8])[:150]
            else:
                show = repr(v)[:300]
            print(f"  {k:48s} {TYPES[t]:5s} {show}")
        types = {}
        rows = []
        for _ in range(nt):
            name = r.s()
            nd = r.u32()
            ne = [r.u64() for _ in range(nd)]
            ty = r.u32()
            off = r.u64()
            types[GGML.get(ty, ty)] = types.get(GGML.get(ty, ty), 0) + 1
            rows.append((name, ne, GGML.get(ty, ty), off))
        print("  tensor types:", types)
        if "--tensors" in sys.argv:
            for name, ne, ty, off in rows:
                print(f"    {name:40s} {str(ne):24s} {ty:6s} @{off}")
        else:
            for name, ne, ty, off in rows[:14]:
                print(f"    {name:40s} {str(ne):24s} {ty:6s} @{off}")


if __name__ == "__main__":
    main()
