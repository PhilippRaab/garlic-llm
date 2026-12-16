"""A small interpreter of GCN gfx701 assembly (the PS4's GPU), for the instructions the 27B's kernels use: it runs the
code LLVM compiled for the console, on the PC, so the binary itself (inline assembly, LDS offsets, waits) can be
checked against numpy before the console is free, and so can hand-made variants of it (pc/tern_evo.py).

Model:
  - wave64: 256 VGPRs x 64 lanes, 104 SGPRs, VCC, EXEC, SCC, M0; VALU results are written only to active lanes;
  - one workgroup at a time, its waves run in turn until s_barrier / s_endpgm (all must arrive to go on);
  - memory loads complete late: at issue their destination registers get a poison value, and the data arrives only
    when an s_waitcnt lets that load go (vmcnt / lgkmcnt in issue order; scalar loads count as lgkm and complete
    last). Code that reads a register before waiting for it reads the poison, and its result comes out wrong;
  - global memory: one byte array (Memory), addresses from Memory.alloc; LDS: a byte array per workgroup.
Kernel ABI (amdhsa, as LLVM compiles Garlic's kernels): s[0:3] private segment buffer (unused), s[4:5] kernel
arguments, then the workgroup id; v0 = the thread's id in the group.

    mem = Memory(64 << 20); a = mem.alloc(n); mem.write(a, array)
    k = parse_kernel(asm_text, "name"); run(k, mem, groups, threads, kernarg_bytes)
"""

import re
import struct

import numpy as np

M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1
POISON = 0xDEADBEEF
LANES = np.arange(64)


class EmuError(RuntimeError):
    pass


# ---- memory -------------------------------------------------------------------------------------------------------

class Memory:
    def __init__(self, size):
        self.data = np.zeros(size, np.uint8)
        self.next = 1 << 16                      # nothing below 64 KiB: a null pointer read fails

    def alloc(self, n, align=256):
        a = (self.next + align - 1) // align * align
        self.next = a + max(int(n), 4)
        if self.next > len(self.data):
            raise MemoryError("emulated memory full")
        return a

    def write(self, addr, arr):
        b = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        self.data[addr:addr + len(b)] = b

    def read(self, addr, n, dtype=np.float32):
        nb = n * np.dtype(dtype).itemsize
        return self.data[addr:addr + nb].copy().view(dtype)

    def check(self, addrs, size):
        if len(addrs) and (int(addrs.min()) < (1 << 16) or int(addrs.max()) + size > len(self.data)):
            raise EmuError(f"global access out of range: {int(addrs.min()):#x}..{int(addrs.max()):#x}")


# ---- parsing --------------------------------------------------------------------------------------------------------

# ("off" is not here: in "buffer_load_dword v0, off, s[0:3], 0" it stands for the absent vector address)
MODS = {"addr64", "offen", "idxen", "glc", "slc", "tfe", "lds", "gds"}


class Inst:
    __slots__ = ("op", "args", "mods", "text", "base", "enc")

    def __init__(self, op, args, mods, text):
        self.op, self.args, self.mods, self.text = op, args, mods, text
        self.enc = ""
        b = op
        for suf in ("_e32", "_e64"):
            if b.endswith(suf):
                b, self.enc = b[:-4], suf[1:]
        self.base = b


class Kernel:
    def __init__(self, name, insts, labels, meta):
        self.name, self.insts, self.labels, self.meta = name, insts, labels, meta


def parse_inst(text):
    t = re.sub(r"offset:swizzle\(SWAP,(\d+)\)", lambda m: f"offset:{31 | (int(m[1]) << 10)}", text)
    t = t.replace(",", " ")
    toks = t.split()
    op, rest = toks[0], toks[1:]
    args, mods = [], {}
    for tok in rest:
        m = re.match(r"^(offset|offset0|offset1):(\S+)$", tok)
        if m:
            mods[m.group(1)] = int(m.group(2), 0)
        elif tok in MODS:
            mods[tok] = True
        else:
            args.append(tok)
    return Inst(op, args, mods, text)


def parse_kernel(asm, name):
    m = re.search(r"^" + re.escape(name) + r":\s.*?\n(.*?)^\.Lfunc_end\d+:", asm, re.S | re.M)
    if not m:
        raise EmuError(f"kernel {name} not found")
    insts, labels = [], {}
    for ln in m.group(1).splitlines():
        s = ln.split(";")[0].strip()
        if not s:
            continue
        lm = re.match(r"^([.\w]+):$", s)
        if lm:
            labels[lm.group(1)] = len(insts)
            continue
        if s.startswith("."):
            continue
        insts.append(parse_inst(s))
    km = re.search(r"\.amdhsa_kernel " + re.escape(name) + r"\n(.*?)\.end_amdhsa_kernel", asm, re.S)
    meta = {}
    for key, v in re.findall(r"\.amdhsa_(\w+) (\d+)", km.group(1)):
        meta[key] = int(v)
    return Kernel(name, insts, labels, meta)


def reg_range(tok):
    """'v12' -> ('v', 12, 1); 'v[4:7]' -> ('v', 4, 4); 's[2:3]' -> ('s', 2, 2)"""
    m = re.match(r"^([vs])\[(\d+):(\d+)\]$", tok)
    if m:
        a, b = int(m.group(2)), int(m.group(3))
        return m.group(1), a, b - a + 1
    m = re.match(r"^([vs])(\d+)$", tok)
    if m:
        return m.group(1), int(m.group(2)), 1
    return None


def f2u(x):
    return int(np.float32(x).view(np.uint32))


# ---- the wave -------------------------------------------------------------------------------------------------------

class Wave:
    def __init__(self, k, wid):
        self.k, self.wid = k, wid
        self.v = np.zeros((256, 64), np.uint32)
        self.s = np.zeros(128, np.uint64)
        self.vcc = 0
        self.exec = M64
        self.scc = 0
        self.m0 = 0
        self.pc = 0
        self.done = False
        self.at_barrier = False
        self.vmq = []        # pending vector memory loads: (kind, regs, values, mask)
        self.lgq = []        # pending LDS loads
        self.smq = []        # pending scalar loads
        self.count = {}

    # -- operands --
    def mask(self):
        return lane_bits(self.exec)

    def sget(self, tok):
        """A scalar operand (32 bits) as int."""
        if tok in ("vcc_lo", "vcc"):
            return self.vcc & M32
        if tok == "vcc_hi":
            return self.vcc >> 32
        if tok in ("exec_lo", "exec"):
            return self.exec & M32
        if tok == "exec_hi":
            return self.exec >> 32
        if tok == "m0":
            return self.m0
        if tok == "scc":
            return self.scc
        r = reg_range(tok)
        if r and r[0] == "s":
            return int(self.s[r[1]])
        return self.lit(tok)

    def sget64(self, tok):
        if tok == "vcc":
            return self.vcc
        if tok == "exec":
            return self.exec
        r = reg_range(tok)
        if r and r[0] == "s":
            return int(self.s[r[1]]) | (int(self.s[r[1] + 1]) << 32)
        v = self.lit(tok)
        return v | (M32 << 32) if v & 0x80000000 and tok.startswith("-") else v

    def sset(self, tok, val):
        val &= M32
        if tok in ("vcc_lo",):
            self.vcc = (self.vcc & (M32 << 32)) | val
        elif tok == "vcc_hi":
            self.vcc = (self.vcc & M32) | (val << 32)
        elif tok == "exec_lo":
            self.exec = (self.exec & (M32 << 32)) | val
        elif tok == "exec_hi":
            self.exec = (self.exec & M32) | (val << 32)
        elif tok == "m0":
            self.m0 = val
        else:
            r = reg_range(tok)
            if not r or r[0] != "s":
                raise EmuError(f"bad scalar destination {tok}")
            self.s[r[1]] = val

    def sset64(self, tok, val):
        val &= M64
        if tok == "vcc":
            self.vcc = val
        elif tok == "exec":
            self.exec = val
        else:
            r = reg_range(tok)
            self.s[r[1]] = val & M32
            self.s[r[1] + 1] = val >> 32

    @staticmethod
    def lit(tok):
        if re.match(r"^-?(0x[0-9a-fA-F]+|\d+)$", tok):
            return int(tok, 0) & M32
        if re.match(r"^-?\d+\.\d*(e-?\d+)?$", tok):
            return f2u(float(tok))
        raise EmuError(f"operand {tok!r} not understood")

    def vget(self, tok):
        """A vector operand: uint32[64] (scalars broadcast)."""
        neg = absm = False
        if tok.startswith("|") and tok.endswith("|"):
            absm, tok = True, tok[1:-1]
        if tok.startswith("-") and (tok[1:2] in ("v", "s", "|")):
            neg, tok = True, tok[1:]
            if tok.startswith("|"):
                absm, tok = True, tok[1:-1]
        r = reg_range(tok)
        if r and r[0] == "v":
            out = self.v[r[1]].copy()
        else:
            out = np.full(64, self.sget(tok), np.uint32)
        if absm:
            out &= np.uint32(0x7FFFFFFF)
        if neg:
            out ^= np.uint32(0x80000000)
        return out

    def vget64(self, tok):
        r = reg_range(tok)
        if r and r[0] == "v":
            return self.v[r[1]].astype(np.uint64) | (self.v[r[1] + 1].astype(np.uint64) << np.uint64(32))
        return np.full(64, self.sget64(tok), np.uint64)

    def vset(self, tok, val, m=None):
        r = reg_range(tok)
        if not r or r[0] != "v":
            raise EmuError(f"bad vector destination {tok}")
        m = self.mask() if m is None else m
        self.v[r[1]][m] = np.asarray(val, np.uint64).astype(np.uint32)[m] if np.ndim(val) else np.uint32(int(val) & M32)

    def vset64(self, tok, val, m=None):
        r = reg_range(tok)
        m = self.mask() if m is None else m
        val = np.asarray(val, np.uint64)
        self.v[r[1]][m] = (val & np.uint64(M32)).astype(np.uint32)[m]
        self.v[r[1] + 1][m] = (val >> np.uint64(32)).astype(np.uint32)[m]

    def bits(self, cond, m=None):
        """A per-lane condition -> 64-bit mask (inactive lanes 0)."""
        m = self.mask() if m is None else m
        c = np.asarray(cond, bool) & m
        return int(np.packbits(c[::-1]).view(">u8")[0]) if c.any() else 0

    def lanes_of(self, val):
        return lane_bits(val)


def lane_bits(val):
    """64-bit mask (Python int) -> bool[64]"""
    return np.unpackbits(np.frombuffer(int(val & M64).to_bytes(8, "little"), np.uint8), bitorder="little").astype(bool)


def gather(buf, addr, size, m):
    """Little-endian loads of `size` bytes (1, 2, 4) at addr[lane] for the active lanes; out of range -> 0."""
    out = np.zeros(64, np.uint32)
    ok = m & (addr >= 0) & (addr + size <= len(buf))
    if ok.any():
        ad = addr[ok]
        val = np.zeros(len(ad), np.uint32)
        for i in range(size):
            val |= buf[ad + i].astype(np.uint32) << np.uint32(8 * i)
        out[ok] = val
    return out


def scatter(buf, addr, val, size, m):
    ok = m & (addr >= 0) & (addr + size <= len(buf))
    lanes = np.nonzero(ok)[0]                        # in lane order: the highest lane wins on equal addresses
    for i in range(size):
        buf[addr[lanes] + i] = ((val[lanes] >> np.uint32(8 * i)) & np.uint32(255)).astype(np.uint8)


def as_f(u):
    return np.asarray(u, np.uint32).view(np.float32)


def as_u(f):
    return np.asarray(f, np.float32).view(np.uint32)


def as_i(u):
    return np.asarray(u, np.uint32).view(np.int32)


def sext(x, bits):
    x = int(x) & ((1 << bits) - 1)
    return x - (1 << bits) if x >> (bits - 1) else x


def sext24(a):
    a = a.astype(np.int64) & 0xFFFFFF
    return np.where(a >= 0x800000, a - 0x1000000, a)


# ---- execution ------------------------------------------------------------------------------------------------------

VALU_CMP = {"eq": np.equal, "ne": np.not_equal, "lg": np.not_equal, "lt": np.less, "le": np.less_equal,
            "gt": np.greater, "ge": np.greater_equal}
SALU_CMP = {"eq": lambda a, b: a == b, "lg": lambda a, b: a != b, "lt": lambda a, b: a < b,
            "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b}
LOAD_SIZES = {"dword": (4, 1), "dwordx2": (4, 2), "dwordx3": (4, 3), "dwordx4": (4, 4), "ubyte": (1, 1),
              "sbyte": (1, 1), "ushort": (2, 1), "sshort": (2, 1), "byte": (1, 1), "short": (2, 1)}


def retire(w, q, keep):
    while len(q) > keep:
        kind, regs, vals, m = q.pop(0)
        if kind == "v":
            for i, r in enumerate(regs):
                w.v[r][m] = vals[i][m]
        else:
            for i, r in enumerate(regs):
                w.s[r] = vals[i]


def waitcnt(w, inst):
    for tok in inst.args:
        m = re.match(r"(vmcnt|lgkmcnt|expcnt)\((\d+)\)", tok)
        if not m:
            continue
        n = int(m.group(2))
        if m.group(1) == "vmcnt":
            retire(w, w.vmq, n)
        elif m.group(1) == "lgkmcnt":
            # LDS loads return in order; scalar loads are assumed to come back last
            while len(w.lgq) + len(w.smq) > n:
                if w.lgq:
                    retire(w, w.lgq, len(w.lgq) - 1)
                else:
                    retire(w, w.smq, len(w.smq) - 1)


def exec_inst(w, inst, mem, lds):
    op, a, base = inst.op, inst.args, inst.base
    w.count[op] = w.count.get(op, 0) + 1
    m = w.mask()

    # ---- control -----------------------------------------------------------------------------------------------
    if op == "s_endpgm":
        retire(w, w.vmq, 0), retire(w, w.lgq, 0), retire(w, w.smq, 0)
        w.done = True
        return
    if op == "s_barrier":
        w.at_barrier = True
        w.pc += 1
        return
    if op == "s_waitcnt":
        waitcnt(w, inst)
        w.pc += 1
        return
    if op in ("s_nop", "s_setprio", "s_sleep", "s_dcache_inv", "buffer_wbinvl1_vol", "buffer_wbinvl1"):
        w.pc += 1
        return
    if op.startswith("s_branch") or op.startswith("s_cbranch"):
        cond = {"s_branch": True, "s_cbranch_scc0": w.scc == 0, "s_cbranch_scc1": w.scc == 1,
                "s_cbranch_vccz": w.vcc == 0, "s_cbranch_vccnz": w.vcc != 0, "s_cbranch_execz": w.exec == 0,
                "s_cbranch_execnz": w.exec != 0}[op]
        w.pc = w.k.labels[a[0]] if cond else w.pc + 1
        return

    # ---- scalar memory -----------------------------------------------------------------------------------------
    if op.startswith("s_load_dword"):
        n = {"s_load_dword": 1, "s_load_dwordx2": 2, "s_load_dwordx4": 4, "s_load_dwordx8": 8,
             "s_load_dwordx16": 16}[op]
        addr = w.sget64(a[1])
        r = reg_range(a[2])
        off = int(w.s[r[1]]) if r else Wave.lit(a[2]) * 4      # immediate offsets count dwords on gfx7
        addr += off
        mem.check(np.array([addr]), 4 * n)
        vals = [int(x) for x in mem.read(addr, n, np.uint32)]
        d = reg_range(a[0])
        regs = list(range(d[1], d[1] + n))
        for rr in regs:
            w.s[rr] = POISON
        w.smq.append(("s", regs, vals, None))
        w.pc += 1
        return

    # ---- vector memory -----------------------------------------------------------------------------------------
    if op in ("buffer_atomic_add", "buffer_atomic_sub", "buffer_atomic_inc"):
        # per active lane, in lane order: old = mem; mem = old + data (inc: + 1); with glc the old value comes back
        desc = w.sget64(a[2])
        bse = desc & ((1 << 48) - 1)
        soff = w.sget(a[3]) if len(a) > 3 else 0
        if inst.mods.get("addr64"):
            addr = w.vget64(a[1]).astype(np.int64) + bse + soff + inst.mods.get("offset", 0)
        elif inst.mods.get("offen"):
            addr = w.vget(a[1]).astype(np.int64) + bse + soff + inst.mods.get("offset", 0)
        else:
            addr = np.full(64, bse + soff + inst.mods.get("offset", 0), np.int64)
        mem.check(addr[m], 4)
        data = w.vget(a[0])
        old = np.zeros(64, np.uint32)
        for lane in np.nonzero(m)[0]:
            at = int(addr[lane])
            o = int(mem.data[at:at + 4].view(np.uint32)[0])
            d = 1 if op == "buffer_atomic_inc" else int(data[lane])
            nv = (o - d) if op == "buffer_atomic_sub" else (o + d)
            mem.data[at:at + 4] = np.frombuffer(int(nv & M32).to_bytes(4, "little"), np.uint8)
            old[lane] = o
        d0 = reg_range(a[0])
        if inst.mods.get("glc"):
            w.v[d0[1]][m] = POISON
            w.vmq.append(("v", [d0[1]], [old], m.copy()))
        else:
            w.vmq.append(("v", [], [], m.copy()))
        w.pc += 1
        return
    if op.startswith("buffer_load_") or op.startswith("buffer_store_"):
        kind = op.split("_", 2)[2]
        size, n = LOAD_SIZES[kind]
        desc = w.sget64(a[2])
        bse = desc & ((1 << 48) - 1)
        soff = w.sget(a[3]) if len(a) > 3 else 0
        if inst.mods.get("addr64"):
            addr = w.vget64(a[1]).astype(np.int64) + bse + soff + inst.mods.get("offset", 0)
        elif inst.mods.get("offen"):
            addr = w.vget(a[1]).astype(np.int64) + bse + soff + inst.mods.get("offset", 0)
        else:
            addr = np.full(64, bse + soff + inst.mods.get("offset", 0), np.int64)
        act = addr[m]
        mem.check(act, size * n)
        d = reg_range(a[0])
        if op.startswith("buffer_load_"):
            vals = []
            for i in range(n):
                vi = gather(mem.data, addr + 4 * i, size, m)
                if kind in ("sbyte", "sshort"):
                    sh = np.uint32(32 - 8 * size)
                    vi = ((vi << sh).view(np.int32) >> np.int32(sh)).view(np.uint32)
                vals.append(vi)
            regs = list(range(d[1], d[1] + n))
            for rr in regs:
                w.v[rr][m] = POISON
            w.vmq.append(("v", regs, vals, m.copy()))
        else:
            for i in range(n):
                scatter(mem.data, addr + 4 * i, w.v[d[1] + i], size, m)
            w.vmq.append(("v", [], [], m.copy()))
        w.pc += 1
        return

    # ---- LDS ---------------------------------------------------------------------------------------------------
    if op == "ds_swizzle_b32":
        offset = inst.mods.get("offset", 0)
        if offset & 0x8000:
            src = (LANES & ~3) | ((offset >> (2 * (LANES & 3))) & 3)
        else:
            src = (LANES & ~31) | ((((LANES & 31) & (offset & 31)) | ((offset >> 5) & 31)) ^ (offset >> 10))
        result = np.where(m[src], w.vget(a[1])[src], np.uint32(0))
        dst = reg_range(a[0])[1]
        w.v[dst][m] = POISON
        w.lgq.append(("v", [dst], [result], m.copy()))
        w.pc += 1
        return
    if op.startswith("ds_"):
        addr = w.vget(a[1] if op.startswith("ds_read") else a[0]).astype(np.int64) + inst.mods.get("offset", 0)
        if op.startswith("ds_read"):
            d = reg_range(a[0])
            if op in ("ds_read2_b32", "ds_read2st64_b32", "ds_read2_b64", "ds_read2st64_b64"):
                unit = (4 if "b32" in op else 8) * (64 if "st64" in op else 1)
                o0, o1 = inst.mods.get("offset0", 0) * unit, inst.mods.get("offset1", 0) * unit
                sz = 4 if "b32" in op else 8
                parts = [(addr + o0, sz), (addr + o1, sz)]
            else:
                kind = op[len("ds_read_"):]
                size = {"b32": 4, "b64": 8, "u8": 1, "i8": 1, "u16": 2, "i16": 2}[kind]
                parts = [(addr, size)]
            vals = []
            for pa, size in parts:
                for i in range(max(1, size // 4)):
                    nbytes = min(size, 4)
                    vi = gather(lds, pa + 4 * i, nbytes, m)
                    if op in ("ds_read_i8", "ds_read_i16"):
                        sh = np.uint32(32 - 8 * nbytes)
                        vi = ((vi << sh).view(np.int32) >> np.int32(sh)).view(np.uint32)
                    vals.append(vi)
            regs = list(range(d[1], d[1] + len(vals)))
            for rr in regs:
                w.v[rr][m] = POISON
            w.lgq.append(("v", regs, vals, m.copy()))
        else:
            if op in ("ds_write2_b32", "ds_write2st64_b32"):
                unit = 4 * (64 if "st64" in op else 1)
                o0, o1 = inst.mods.get("offset0", 0) * unit, inst.mods.get("offset1", 0) * unit
                b0 = w.vget(a[0]).astype(np.int64)
                writes = [(b0 + o0, w.vget(a[1]), 4), (b0 + o1, w.vget(a[2]), 4)]
            elif op in ("ds_write2_b64", "ds_write2st64_b64"):
                unit = 8 * (64 if "st64" in op else 1)
                o0, o1 = inst.mods.get("offset0", 0) * unit, inst.mods.get("offset1", 0) * unit
                b0 = w.vget(a[0]).astype(np.int64)
                writes = []
                for o, src in ((o0, a[1]), (o1, a[2])):
                    v64 = w.vget64(src)
                    writes += [(b0 + o, (v64 & np.uint64(M32)).astype(np.uint32), 4),
                               (b0 + o + 4, (v64 >> np.uint64(32)).astype(np.uint32), 4)]
            else:
                kind = op[len("ds_write_"):]
                size = {"b32": 4, "b64": 8, "b8": 1, "b16": 2}[kind]
                if size == 8:
                    v64 = w.vget64(a[1])
                    writes = [(addr, (v64 & np.uint64(M32)).astype(np.uint32), 4),
                              (addr + 4, (v64 >> np.uint64(32)).astype(np.uint32), 4)]
                else:
                    writes = [(addr, w.vget(a[1]), size)]
            for pa, val, size in writes:
                scatter(lds, pa, np.asarray(val, np.uint32), size, m)
            w.lgq.append(("v", [], [], m.copy()))
        w.pc += 1
        return

    # ---- SALU --------------------------------------------------------------------------------------------------
    if op.startswith("s_"):
        exec_salu(w, inst)
        w.pc += 1
        return

    # ---- VALU --------------------------------------------------------------------------------------------------
    if op.startswith("v_"):
        exec_valu(w, inst, m)
        w.pc += 1
        return
    raise EmuError(f"instruction not implemented: {inst.text}")


def exec_salu(w, inst):
    op, a = inst.op, inst.args
    if op in ("s_mov_b32",):
        w.sset(a[0], w.sget(a[1]))
    elif op == "s_movk_i32":
        w.sset(a[0], sext(Wave.lit(a[1]), 16))
    elif op in ("s_addk_i32", "s_mulk_i32"):
        x, k = sext(w.sget(a[0]), 32), sext(Wave.lit(a[1]), 16)
        r = x + k if op == "s_addk_i32" else x * k
        if op == "s_addk_i32":
            w.scc = int(r != sext(r, 32))          # signed overflow
        w.sset(a[0], r)
    elif op == "s_mov_b64":
        w.sset64(a[0], w.sget64(a[1]))
    elif op == "s_not_b64":
        w.sset64(a[0], ~w.sget64(a[1]))
        w.scc = int(w.sget64(a[0]) != 0)
    elif op in ("s_and_saveexec_b64", "s_or_saveexec_b64", "s_andn2_saveexec_b64"):
        old = w.exec
        src = w.sget64(a[1])
        w.exec = {"s_and_saveexec_b64": src & old, "s_or_saveexec_b64": src | old,
                  "s_andn2_saveexec_b64": src & ~old & M64}[op]
        w.sset64(a[0], old)
        w.scc = int(w.exec != 0)
    elif op.endswith("_b64") and op[2:].split("_")[0] in ("and", "or", "xor", "andn2", "orn2", "nand", "nor", "xnor"):
        x, y = w.sget64(a[1]), w.sget64(a[2])
        f = op[2:].split("_")[0]
        r = {"and": x & y, "or": x | y, "xor": x ^ y, "andn2": x & ~y, "orn2": x | (~y & M64), "nand": ~(x & y),
             "nor": ~(x | y), "xnor": ~(x ^ y)}[f] & M64
        w.sset64(a[0], r)
        w.scc = int(r != 0)
    elif op.endswith("_b32") and op[2:].split("_")[0] in ("and", "or", "xor", "andn2", "orn2", "nand", "nor"):
        x, y = w.sget(a[1]), w.sget(a[2])
        f = op[2:].split("_")[0]
        r = {"and": x & y, "or": x | y, "xor": x ^ y, "andn2": x & ~y, "orn2": x | ~y, "nand": ~(x & y),
             "nor": ~(x | y)}[f] & M32
        w.sset(a[0], r)
        w.scc = int(r != 0)
    elif op in ("s_add_u32", "s_addc_u32", "s_sub_u32", "s_subb_u32"):
        x, y = w.sget(a[1]), w.sget(a[2])
        if op == "s_add_u32":
            r = x + y
            w.scc = int(r > M32)
        elif op == "s_addc_u32":
            r = x + y + w.scc
            w.scc = int(r > M32)
        elif op == "s_sub_u32":
            r = x - y
            w.scc = int(r < 0)
        else:
            r = x - y - w.scc
            w.scc = int(r < 0)
        w.sset(a[0], r)
    elif op in ("s_add_i32", "s_sub_i32"):
        x, y = sext(w.sget(a[1]), 32), sext(w.sget(a[2]), 32)
        r = x + y if op == "s_add_i32" else x - y
        w.scc = int(r != sext(r, 32))
        w.sset(a[0], r)
    elif op == "s_mul_i32":
        w.sset(a[0], sext(w.sget(a[1]), 32) * sext(w.sget(a[2]), 32))
    elif op in ("s_lshl_b32", "s_lshr_b32", "s_ashr_i32"):
        x, sh = w.sget(a[1]), w.sget(a[2]) & 31
        r = {"s_lshl_b32": x << sh, "s_lshr_b32": x >> sh, "s_ashr_i32": sext(x, 32) >> sh}[op] & M32
        w.sset(a[0], r)
        w.scc = int(r != 0)
    elif op in ("s_lshl_b64", "s_lshr_b64"):
        x, sh = w.sget64(a[1]), w.sget(a[2]) & 63
        r = (x << sh if op == "s_lshl_b64" else x >> sh) & M64
        w.sset64(a[0], r)
        w.scc = int(r != 0)
    elif op.startswith("s_cselect"):
        if op.endswith("b64"):
            w.sset64(a[0], w.sget64(a[1]) if w.scc else w.sget64(a[2]))
        else:
            w.sset(a[0], w.sget(a[1]) if w.scc else w.sget(a[2]))
    elif op.startswith("s_cmp_") or op.startswith("s_cmpk_"):
        _, kind, cmp_, typ = op.split("_")
        x = w.sget(a[0])
        y = w.sget(a[1]) if kind == "cmp" else Wave.lit(a[1]) & 0xFFFF
        if typ == "i32":
            x, y = sext(x, 32), (sext(y, 32) if kind == "cmp" else sext(y, 16))
        w.scc = int(SALU_CMP[cmp_](x, y))
    elif op in ("s_bfe_u32", "s_bfe_i32"):
        x, ctl = w.sget(a[1]), w.sget(a[2])
        off, wid = ctl & 31, (ctl >> 16) & 127
        r = (x >> off) & ((1 << wid) - 1) if wid else 0
        if op == "s_bfe_i32" and wid:
            r = sext(r, wid)
        w.sset(a[0], r)
        w.scc = int((r & M32) != 0)
    elif op in ("s_sext_i32_i8", "s_sext_i32_i16"):
        w.sset(a[0], sext(w.sget(a[1]), 8 if op.endswith("i8") else 16))
    elif op in ("s_min_u32", "s_max_u32", "s_min_i32", "s_max_i32"):
        x, y = w.sget(a[1]), w.sget(a[2])
        if op.endswith("i32"):
            x, y = sext(x, 32), sext(y, 32)
        r = min(x, y) if "min" in op else max(x, y)
        w.scc = int(r == x)
        w.sset(a[0], r)
    elif op in ("s_bcnt1_i32_b64", "s_bcnt1_i32_b32"):
        v = w.sget64(a[1]) if op.endswith("b64") else w.sget(a[1])
        r = bin(v).count("1")
        w.sset(a[0], r)
        w.scc = int(r != 0)
    elif op == "s_bfm_b32":
        w.sset(a[0], ((1 << (w.sget(a[1]) & 31)) - 1) << (w.sget(a[2]) & 31))
    else:
        raise EmuError(f"SALU instruction not implemented: {inst.text}")


def exec_valu(w, inst, m):
    op, a, b, enc = inst.op, inst.args, inst.base, inst.enc
    if b == "v_mov_b32":
        w.vset(a[0], w.vget(a[1]), m)
    elif b in ("v_add_i32", "v_sub_i32", "v_subrev_i32"):
        cd = "vcc" if enc == "e32" else a[1]
        x, y = w.vget(a[2]).astype(np.int64), w.vget(a[3]).astype(np.int64)
        if b == "v_subrev_i32":
            x, y = y, x
        r = x + y if b == "v_add_i32" else x - y
        carry = (r > M32) if b == "v_add_i32" else (r < 0)
        w.vset(a[0], r & M32, m)
        w.sset64(cd, w.bits(carry, m))
    elif b in ("v_addc_u32", "v_subb_u32", "v_subbrev_u32"):
        cd = "vcc" if enc == "e32" else a[1]
        cin = w.lanes_of(w.sget64(a[4] if len(a) > 4 else "vcc")).astype(np.int64)
        x, y = w.vget(a[2]).astype(np.int64), w.vget(a[3]).astype(np.int64)
        if b == "v_subbrev_u32":
            x, y = y, x
        r = x + y + cin if b == "v_addc_u32" else x - y - cin
        carry = (r > M32) if b == "v_addc_u32" else (r < 0)
        w.vset(a[0], r & M32, m)
        w.sset64(cd, w.bits(carry, m))
    elif b in ("v_and_b32", "v_or_b32", "v_xor_b32"):
        x, y = w.vget(a[1]), w.vget(a[2])
        w.vset(a[0], {"v_and_b32": x & y, "v_or_b32": x | y, "v_xor_b32": x ^ y}[b], m)
    elif b == "v_not_b32":
        w.vset(a[0], ~w.vget(a[1]), m)
    elif b in ("v_lshrrev_b32", "v_lshlrev_b32", "v_ashrrev_i32", "v_lshr_b32", "v_lshl_b32", "v_ashr_i32"):
        rev = "rev" in b
        sh, x = (w.vget(a[1]), w.vget(a[2])) if rev else (w.vget(a[2]), w.vget(a[1]))
        sh = (sh & 31).astype(np.uint32)
        if "lshr" in b:
            r = x >> sh
        elif "lshl" in b:
            r = (x.astype(np.uint64) << sh.astype(np.uint64)) & np.uint64(M32)
        else:
            r = as_i(x) >> sh.astype(np.int32)
        w.vset(a[0], np.asarray(r).astype(np.int64) & M32, m)
    elif b in ("v_lshl_b64", "v_lshr_b64", "v_ashr_i64"):
        x, sh = w.vget64(a[1]), (w.vget(a[2]) & 63).astype(np.uint64)
        if b == "v_lshl_b64":
            r = x << sh
        elif b == "v_lshr_b64":
            r = x >> sh
        else:
            r = (x.view(np.int64) >> sh.astype(np.int64)).view(np.uint64)
        w.vset64(a[0], r, m)
    elif b == "v_alignbit_b32":
        hi, lo, sh = w.vget(a[1]).astype(np.uint64), w.vget(a[2]).astype(np.uint64), (w.vget(a[3]) & 31)
        w.vset(a[0], (((hi << np.uint64(32)) | lo) >> sh.astype(np.uint64)) & np.uint64(M32), m)
    elif b == "v_alignbyte_b32":
        hi, lo, sh = w.vget(a[1]).astype(np.uint64), w.vget(a[2]).astype(np.uint64), (w.vget(a[3]) & 3) * 8
        w.vset(a[0], (((hi << np.uint64(32)) | lo) >> sh.astype(np.uint64)) & np.uint64(M32), m)
    elif b == "v_bfi_b32":
        s0, s1, s2 = w.vget(a[1]), w.vget(a[2]), w.vget(a[3])
        w.vset(a[0], (s0 & s1) | (~s0 & s2), m)
    elif b in ("v_bfe_u32", "v_bfe_i32"):
        x = w.vget(a[1]).astype(np.int64)
        off, wid = (w.vget(a[2]) & 31).astype(np.int64), (w.vget(a[3]) & 31).astype(np.int64)
        r = (x >> off) & ((np.int64(1) << wid) - 1)
        if b == "v_bfe_i32":
            r = np.where((wid > 0) & ((r >> np.maximum(wid - 1, 0)) & 1 == 1), r - (np.int64(1) << wid), r)
        w.vset(a[0], np.where(wid == 0, 0, r) & M32, m)
    elif b == "v_bcnt_u32_b32":
        x, acc = w.vget(a[1]), w.vget(a[2]).astype(np.int64)
        cnt = np.array([bin(int(v)).count("1") for v in x], np.int64)
        w.vset(a[0], (cnt + acc) & M32, m)
    elif b in ("v_min_u32", "v_max_u32", "v_min_i32", "v_max_i32"):
        x, y = w.vget(a[1]), w.vget(a[2])
        if b.endswith("i32"):
            x, y = as_i(x), as_i(y)
        r = np.minimum(x, y) if "min" in b else np.maximum(x, y)
        w.vset(a[0], np.asarray(r).astype(np.int64) & M32, m)
    elif b in ("v_mul_u32_u24", "v_mul_i32_i24", "v_mad_u32_u24", "v_mad_i32_i24", "v_mul_hi_u32_u24",
               "v_mul_hi_i32_i24"):
        x, y = w.vget(a[1]).astype(np.int64), w.vget(a[2]).astype(np.int64)
        if "i24" in b:
            x, y = sext24(x), sext24(y)
        else:
            x, y = x & 0xFFFFFF, y & 0xFFFFFF
        p = x * y
        if b.startswith("v_mad"):
            p = p + w.vget(a[3]).astype(np.int64)
        if "hi" in b:
            p = p >> 32
        w.vset(a[0], p & M32, m)
    elif b in ("v_mul_lo_u32", "v_mul_lo_i32", "v_mul_hi_u32", "v_mul_hi_i32"):
        x, y = w.vget(a[1]), w.vget(a[2])
        if b.endswith("i32"):
            p = as_i(x).astype(np.int64) * as_i(y).astype(np.int64)
            r = (p >> 32) if "hi" in b else p
            w.vset(a[0], r & M32, m)
        else:
            p = [int(xx) * int(yy) for xx, yy in zip(x, y)]
            r = [(pp >> 32) if "hi" in b else pp for pp in p]
            w.vset(a[0], np.array([rr & M32 for rr in r], np.uint64), m)
    elif b == "v_mad_u64_u32":
        x, y, c = w.vget(a[2]), w.vget(a[3]), w.vget64(a[4])
        r = [int(xx) * int(yy) + int(cc) for xx, yy, cc in zip(x, y, c)]
        w.vset64(a[0], np.array([rr & M64 for rr in r], np.uint64), m)
        w.sset64(a[1], w.bits(np.array([rr > M64 for rr in r]), m))
    elif b in ("v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"):
        # the number of set bits of src0 among the lanes below this one (low or high half of the 64-lane mask)
        src, acc = w.vget(a[1]).astype(np.uint64), w.vget(a[2]).astype(np.int64)
        if b.endswith("lo_u32_b32"):
            below = np.where(LANES < 32, (np.uint64(1) << LANES.astype(np.uint64)) - np.uint64(1), np.uint64(M32))
        else:
            below = np.where(LANES >= 32, (np.uint64(1) << np.maximum(LANES - 32, 0).astype(np.uint64)) - np.uint64(1),
                             np.uint64(0))
        cnt = np.array([bin(int(x)).count("1") for x in (src & below)], np.int64)
        w.vset(a[0], (cnt + acc) & M32, m)
    elif b == "v_readfirstlane_b32":
        act = np.nonzero(m)[0]
        lane = act[0] if len(act) else 0
        w.sset(a[0], int(w.vget(a[1])[lane]))
    elif b == "v_readlane_b32":
        w.sset(a[0], int(w.vget(a[1])[w.sget(a[2]) & 63]))
    elif b == "v_writelane_b32":
        d = reg_range(a[0])
        w.v[d[1]][w.sget(a[2]) & 63] = w.sget(a[1])
    elif b == "v_cndmask_b32":
        sel = w.lanes_of(w.sget64("vcc" if enc == "e32" or len(a) < 4 else a[3]))
        w.vset(a[0], np.where(sel, w.vget(a[2]), w.vget(a[1])), m)
    elif b.startswith("v_cmp_") or b.startswith("v_cmpx_"):
        parts = b.split("_")
        cmp_, typ = parts[2], parts[3]
        dst = "vcc" if enc == "e32" else a[0]
        srcs = a if enc == "e32" else a[1:]
        if enc == "e32":
            srcs = a[1:]
        x, y = w.vget(srcs[0]), w.vget(srcs[1])
        if typ == "i32":
            x, y = as_i(x), as_i(y)
        elif typ == "f32":
            x, y = as_f(x), as_f(y)
        res = w.bits(VALU_CMP[cmp_](x, y), m)
        w.sset64(dst, res)
        if parts[1] == "cmpx":
            w.exec = res
    # ---- float ------------------------------------------------------------------------------------------------
    elif b in ("v_max3_f32", "v_min3_f32", "v_med3_f32", "v_max3_i32", "v_min3_i32", "v_med3_i32",
               "v_max3_u32", "v_min3_u32", "v_med3_u32"):
        x, y, z = (w.vget(t) for t in a[1:4])
        if b.endswith("f32"):
            x, y, z = as_f(x), as_f(y), as_f(z)
        elif b.endswith("i32"):
            x, y, z = as_i(x), as_i(y), as_i(z)
        st = np.stack([x, y, z])
        if b.startswith("v_max3"):
            r = np.fmax(np.fmax(x, y), z) if b.endswith("f32") else st.max(axis=0)
        elif b.startswith("v_min3"):
            r = np.fmin(np.fmin(x, y), z) if b.endswith("f32") else st.min(axis=0)
        else:
            r = np.median(st, axis=0).astype(st.dtype)
        w.vset(a[0], as_u(r) if b.endswith("f32") else np.asarray(r).astype(np.int64) & M32, m)
    elif b in ("v_mul_f32", "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_max_f32", "v_min_f32"):
        x, y = as_f(w.vget(a[1])), as_f(w.vget(a[2]))
        with np.errstate(all="ignore"):
            r = {"v_mul_f32": x * y, "v_add_f32": x + y, "v_sub_f32": x - y, "v_subrev_f32": y - x,
                 "v_max_f32": np.fmax(x, y), "v_min_f32": np.fmin(x, y)}[b]
        w.vset(a[0], as_u(r), m)
    elif b in ("v_mac_f32", "v_mad_f32", "v_fma_f32"):
        x, y = as_f(w.vget(a[1])), as_f(w.vget(a[2]))
        c = as_f(w.vget(a[0])) if b == "v_mac_f32" else as_f(w.vget(a[3]))
        with np.errstate(all="ignore"):
            r = (x.astype(np.float64) * y + c).astype(np.float32) if b == "v_fma_f32" else (x * y) + c
        w.vset(a[0], as_u(r), m)
    elif b in ("v_madmk_f32", "v_madak_f32"):
        # madmk: d = s0 * K + s1; madak: d = s0 * s1 + K (K a literal)
        x, y, c = as_f(w.vget(a[1])), as_f(w.vget(a[2])), as_f(w.vget(a[3]))   # both: operand 1 * 2 + 3
        with np.errstate(all="ignore"):
            w.vset(a[0], as_u((x * y) + c), m)
    elif b == "v_cvt_f16_f32":
        with np.errstate(all="ignore"):
            h = as_f(w.vget(a[1])).astype(np.float16).view(np.uint16).astype(np.uint32)   # round to nearest even
        w.vset(a[0], h, m)
    elif b in ("v_cvt_f32_i32", "v_cvt_f32_u32"):
        x = w.vget(a[1])
        r = as_i(x).astype(np.float32) if b.endswith("i32") else x.astype(np.float32)
        w.vset(a[0], as_u(r), m)
    elif b in ("v_cvt_u32_f32", "v_cvt_i32_f32"):
        x = as_f(w.vget(a[1])).astype(np.float64)
        x = np.where(np.isnan(x), 0, np.trunc(x))
        if b == "v_cvt_u32_f32":
            r = np.clip(x, 0, M32).astype(np.int64)
        else:
            r = np.clip(x, -2 ** 31, 2 ** 31 - 1).astype(np.int64)
        w.vset(a[0], r & M32, m)
    elif b in ("v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2", "v_cvt_f32_ubyte3"):
        k = int(b[-1])
        w.vset(a[0], as_u(((w.vget(a[1]) >> np.uint32(8 * k)) & np.uint32(255)).astype(np.float32)), m)
    elif b == "v_cvt_f32_f16":
        h = (w.vget(a[1]) & 0xFFFF).astype(np.uint16).view(np.float16)
        w.vset(a[0], as_u(h.astype(np.float32)), m)
    elif b in ("v_rcp_iflag_f32", "v_rcp_f32"):
        with np.errstate(all="ignore"):
            w.vset(a[0], as_u(np.float32(1) / as_f(w.vget(a[1]))), m)
    elif b in ("v_rsq_f32", "v_sqrt_f32", "v_exp_f32", "v_log_f32", "v_rndne_f32", "v_trunc_f32", "v_floor_f32",
               "v_fract_f32"):
        x = as_f(w.vget(a[1])).astype(np.float64)
        with np.errstate(all="ignore"):
            r = {"v_rsq_f32": lambda: 1 / np.sqrt(x), "v_sqrt_f32": lambda: np.sqrt(x), "v_exp_f32": lambda: 2 ** x,
                 "v_log_f32": lambda: np.log2(x), "v_rndne_f32": lambda: np.rint(x),
                 "v_trunc_f32": lambda: np.trunc(x), "v_floor_f32": lambda: np.floor(x),
                 "v_fract_f32": lambda: x - np.floor(x)}[b]()
        w.vset(a[0], as_u(r.astype(np.float32)), m)
    else:
        raise EmuError(f"VALU instruction not implemented: {inst.text}")


def run(k, mem, groups, threads, kernarg, max_steps=50_000_000):
    """Run kernel k for `groups` workgroups of `threads` threads with the given kernel-argument bytes.
    Returns the dynamic instruction counts (summed over waves)."""
    karg = mem.alloc(len(kernarg) + 64)
    mem.write(karg, np.frombuffer(bytes(kernarg) + bytes(64), np.uint8))
    nusr = k.meta.get("user_sgpr_count", 6)
    lds_size = max(k.meta.get("group_segment_fixed_size", 0), 4)
    counts = {}
    steps = 0
    for g in range(groups):
        lds = np.zeros(lds_size, np.uint8)
        waves = []
        for wi in range((threads + 63) // 64):
            w = Wave(k, wi)
            w.s[4] = karg & M32
            w.s[5] = karg >> 32
            if k.meta.get("system_sgpr_workgroup_id_x", 1):
                w.s[nusr] = g
            w.v[0] = (wi * 64 + LANES).astype(np.uint32)
            n_act = min(64, threads - wi * 64)
            w.exec = (1 << n_act) - 1
            waves.append(w)
        while True:
            progressed = False
            for w in waves:
                while not w.done and not w.at_barrier:
                    if w.pc >= len(k.insts):
                        raise EmuError("ran past the end of the kernel")
                    exec_inst(w, k.insts[w.pc], mem, lds)
                    steps += 1
                    progressed = True
                    if steps > max_steps:
                        raise EmuError("too many steps")
            live = [w for w in waves if not w.done]
            if not live:
                break
            if all(w.at_barrier for w in live):
                for w in live:
                    w.at_barrier = False
                continue
            if not progressed:
                raise EmuError("deadlock: some waves wait at a barrier the others never reach")
        for w in waves:
            for op, c in w.count.items():
                counts[op] = counts.get(op, 0) + c
    return counts


def pack_args(spec, *values):
    """Kernel arguments as LLVM lays them out: pointers 8-aligned 8 bytes, uint / float 4 bytes."""
    out = bytearray()
    for kind, v in zip(spec, values):
        size, fmt = (8, "<Q") if kind == "p" else (4, "<I" if kind == "u" else "<f")
        out += bytes((-len(out)) % size)
        out += struct.pack(fmt, v)
    return bytes(out)
