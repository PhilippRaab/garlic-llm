"""Build Garlic LLM (chat/*.c + MicroPython + chat/assets) as a fake PKG with the OpenOrbis toolchain (see build.py).

Run: python build_chat.py           -> build/chat/IV0000-PSAI00001_00-PS4LOCALAICHAT01.pkg ("Garlic LLM 9B", Qwen3.5-9B)
     python build_chat.py --4b      -> "Garlic LLM 4B" (PSAI00002), a second app that installs next to the first
     python build_chat.py --27b     -> "Garlic LLM 27B" (PSAI00027): Ternary Bonsai 2.5 27B (chat/assets_27b,
                                       pc/convert_27b.py), without voice or dictation (GARLIC_27B), with
                                       FLEX_MIB_27B of flexible memory: everything else goes to the model
     --upload                       -> also copies the package to the console (/data/pkg/), see PS4_IP in build.py
     --full                         -> the all-in-one package, with the weights inside: models/<file> goes to
                                       /app0/models, where the app looks first (chat/engine.c weights_locate)
     --test                         -> "Garlic LLM test" (PSAI00009): the same program under its own title, so it
                                       installs next to Garlic LLM and leaves it as it is (a start test on a console)
     --dual                         -> the package with both models: "Garlic LLM" (PSAI00001, as the 9B, which it
                                       replaces), the 9B's program as eboot.bin and the 27B's as eboot27.bin
                                       (--lean), both with DUAL_FLEX, the 27B's own files in assets/27b; the app starts
                                       the model chosen last and switches in Settings or for an API request
                                       (chat/main.c, DUAL_*). With --full: the weights of both
     --lean                         -> (the 27B's default; --no-lean leaves it out) more direct memory for the model:
                                       16 MiB of screen copies instead of 32 (the other two copies in malloc), 16 MiB
                                       left to the system's dialogs instead of 32, 2 MiB of kernel arguments instead
                                       of 4 (16 tokens per submission without the batched prompt) (GARLIC_LEAN)
     --flex=N                       -> the program declares its memory (chat/mem/mem_param.c): N MiB of flexible memory
                                       (system RAM) and the extended memory, so the direct memory (the GPU's) is
                                       5248 - (N + 64) MiB on a base PS4 instead of 4608. The 9B does it by default with
                                       FLEX_MIB_9B; --flex=0 builds it without (the kernel's defaults), as the 4B.
The console's own second block of direct memory comes in through chat/ext_mem_ps4.c (chat/ext_mem.h: its
ext_mem_open and ext_mem_close take the place of chat/ext_mem.c's defaults), built like every file in chat/.
The package gets chat/assets plus the files of its model: chat/assets_9b or chat/assets_4b.
Icon and home screen background: chat/sce_sys (pc/make_brand.py).
Without --full the model weights are not in the package: they stay in /data (see model.idx).
"""

import os
import shutil
import struct
import subprocess
import sys
import zlib

import build as b

ROOT = b.ROOT
OUT = ROOT / "build" / "chat"
PKGDIR = OUT / "pkg"
B27 = "--27b" in sys.argv
DUAL = "--dual" in sys.argv
ORNITH = "--ornith" in sys.argv
if DUAL and (B27 or "--4b" in sys.argv):
    sys.exit("--dual is the package with the 9B and the 27B: not with --27b or --4b")
if ORNITH and (B27 or "--4b" in sys.argv):
    sys.exit("--ornith is the Ornith-1.5-9B package (alone or with --dual): not with --27b or --4b")
if "--4b" in sys.argv:
    TITLE, VERSION, TITLE_ID, SUFFIX = "Garlic LLM 4B", "1.17", "PSAI00002", "02"
    REMOTE = "/data/pkg/Garlic-LLM-4B.pkg"
elif B27:
    TITLE, VERSION, TITLE_ID, SUFFIX = "Garlic LLM 27B", "1.22", "PSAI00027", "27"
    REMOTE = "/data/pkg/Garlic-LLM-27B.pkg"
elif ORNITH and DUAL:
    TITLE, VERSION, TITLE_ID, SUFFIX = "Garlic Ornith Dual", "1.22", "PSAI00016", "16"
    REMOTE = "/data/pkg/Garlic-Ornith-Dual.pkg"
elif ORNITH:
    TITLE, VERSION, TITLE_ID, SUFFIX = "Garlic Ornith 9B", "1.22", "PSAI00015", "15"
    REMOTE = "/data/pkg/Garlic-Ornith-9B.pkg"
else:
    # the 9B alone is "Garlic LLM 9B"; the package with both, which takes its place under the same title ID, is the
    # plain "Garlic LLM": the home screen's name says which one is installed
    TITLE, VERSION, TITLE_ID, SUFFIX = ("Garlic LLM" if DUAL else "Garlic LLM 9B"), "1.22", "PSAI00001", "01"
    REMOTE = "/data/pkg/Garlic-LLM.pkg"
if "--test" in sys.argv:
    TITLE, TITLE_ID, SUFFIX = TITLE.replace("Garlic LLM", "Garlic LLM test"), "PSAI00009", "09"
    REMOTE = "/data/pkg/Garlic-LLM-test.pkg"
    if B27:   # (its own test title, so the 9B's test app stays installed)
        TITLE_ID, SUFFIX, REMOTE = "PSAI00029", "29", "/data/pkg/Garlic-LLM-27B-test.pkg"
FULL = "--full" in sys.argv
# Flexible memory declared in the program (MiB), or None for the kernel's defaults (448 MiB flexible, no extended
# memory). The 9B keeps the 448 MiB it always had: the dictation's weights (Parakeet or Nemotron, ~339 MiB), which
# Python borrows while a program runs, malloc's ~80 (fonts, tokenizer, dictionaries) and ~33 to spare. What it gains
# is the extended memory: 4736 MiB of direct memory instead of 4608, and on a PS4 Pro in Neo mode 256 MiB more
# (chat/mem/mem_param.c).
FLEX_MIB_9B = 448
# The 27B mode has no dictation: its flexible memory is malloc's (~70 MiB: fonts, tokenizer, the conversation, the
# embedding row cache) and Python's heap and stack (16 + 8 MiB; pyrun.c tries smaller heaps if they are not free). Each
# MiB less here is one more for the model (pc/budget_27b.py); the boot log says how much is left free.
FLEX_MIB_27B = 64
# The package with both: one memory split for the two programs. The system sets it from eboot.bin (the 9B's) when the
# app starts, and a program started in another's place keeps it (measured: the 27B's own 64 MiB were ignored and it
# had the 9B's 4654 MiB of GPU memory). With 112 MiB, measured on a base PS4: the 9B uses 4905 of 4990 MiB of GPU
# memory, as it keeps the dictation's weights there instead of in system RAM, with 64K of context and 40 MiB of system
# RAM left (Python takes a 32 MiB heap); the 27B in its lean mode uses 5006 of 5022, the whole model at 32K with its
# MTP head, and leaves 63 MiB of system RAM.
DUAL_FLEX = 112
FLEX_MIB = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--flex=")),
                None if "--4b" in sys.argv else FLEX_MIB_27B if B27 else DUAL_FLEX if DUAL else FLEX_MIB_9B) or None
# the weights of the all-in-one package (the names the .idx files give, see weights_locate)
FULL_MODELS = (["qwen3.5-4b-q4i.bin"] if "--4b" in sys.argv else ["qwen3.5-9b-q4s.bin", "qwen3.5-9b-mtp.bin"]) +     ["parakeet-v3-q4i.bin", "nemotron-3.5-asr-q4i.bin", "chatterbox-t3.bin", "chatterbox-s3gen-mf.bin"]
# The 27B: its weights, and the dictation's (loaded on demand while the user dictates, chat/engine_asr27.inc)
FULL_27B = ["bonsai-2.5-27b-t1.bin", "parakeet-v3-q4i.bin", "nemotron-3.5-asr-q4i.bin"]
if B27:
    FULL_MODELS = FULL_27B
if DUAL:
    FULL_MODELS += [m for m in FULL_27B if m not in FULL_MODELS]
# The 27B's own files in the package with both (assets/27b): its model's, and the dictation's index and vocabulary,
# which asr27_load reads from the same folder
DUAL_27B_SHARED = ["asr.idx", "asr_nm.idx", "asr_vocab.bin", "asr_nm_vocab.bin"]
# The 27B mode's package leaves out the voice's files (they would never be read). The dictation's index and vocabulary
# stay: the 27B loads the dictation model while the user dictates (chat/engine_asr27.inc)
NOT_27B = ["t3*", "s3g*", "tts_tok.bin", "ru_stress.bin", "ja_kana.bin"]
CONTENT_ID = f"IV0000-{TITLE_ID}_00-PS4LOCALAICHAT{SUFFIX}"
# BODY_NOTE: PkgTool sizes the PlayGo chunk hashes (4 bytes per 64 KiB of package) before it rounds the package body
# (icon0.png, pic1.png, param.sfo and the PKG's own tables, about 153 KB) up to 512 KiB, and it counts the body without
# the hashes. When body and hashes together cross a 512 KiB line the package is 512 KiB longer than it counted, and
# below about 8.6 GB its spare hashes do not cover that: pkg_build stops with "Playgo Chunk hash file was not allocated
# enough space". With the body as it is, that happens for packages of about 6.1 to 8.6 GB (the 27B's full package is
# 7.2 GB; the 9B's, 6.0 GB, is 4 KB under the line). So a full package's pic1.png carries a text chunk (PNG readers
# skip it; the picture is the same) that brings the body without the hashes to BODY_TARGET, just past the line: the
# hashes then land inside the same block for any package up to about 8.7 GB, and past 8.6 GB the spare hashes cover
# the extra block. BODY_TABLES is the rest of the body (its offset and the tables), measured on a built package's
# entry table; it changes only with the files in sce_sys.
BODY_TABLES = 23536
BODY_TARGET = (512 + 16) << 10
SOURCES = sorted((ROOT / "chat").glob("*.c"))
MEM_PARAM = ROOT / "chat" / "mem" / "mem_param.c"
MP = ROOT / "chat" / "py" / "mp"
MP_SOURCES = sorted([*(MP / "py").glob("*.c"), *(MP / "extmod").glob("*.c"), *(MP / "shared" / "runtime").glob("*.c"),
                     ROOT / "chat" / "py" / "garlic_str.c"])
MP_FLAGS = [f"-I{ROOT / 'chat' / 'py'}", f"-I{MP}", "-DNDEBUG", "-std=gnu99", "-fno-strict-aliasing",
            "-Wno-unused-function", "-Wno-unused-variable", "-Wno-unused-but-set-variable"]
LIBS = ["-lc", "-lm", "-lkernel", "-lSceGnmDriver", "-lSceVideoOut", "-lScePad", "-lSceUserService", "-lSceSysmodule",
        "-lSceImeDialog", "-lSceCommonDialog", "-lSceAudioIn", "-lSceAudioOut", "-lSceSystemService", "-lSceNet"]


def compile_all(b27=B27, flex=FLEX_MIB, lean="--no-lean" not in sys.argv, objdir=OUT / "obj"):
    """Every C file, in parallel; MicroPython's objects (the same for every model) are kept between builds while
    unchanged. The package with both models compiles the app twice: the 27B's program in its own folder (obj27)."""
    objdir.mkdir(parents=True, exist_ok=True)
    mpdir = OUT / "obj"
    mpdir.mkdir(parents=True, exist_ok=True)
    config = max(p.stat().st_mtime for p in (ROOT / "chat" / "py").glob("*.h"))
    jobs = []
    for src in SOURCES:
        model = ["-DGARLIC_4B"] if "--4b" in sys.argv else ["-DGARLIC_27B"] if b27 else ["-DGARLIC_VISION"]
        if ORNITH:
            model.append("-DGARLIC_ORNITH")
            if DUAL:
                model.append("-DGARLIC_ORNITH_DUAL")
        if b27 and lean:
            model.append("-DGARLIC_LEAN")
        if flex:
            model.append(f"-DGARLIC_FLEX_MIB={flex}")   # (for the log: chat/main.c boot_report)
        jobs.append((src, objdir / (src.stem + ".o"), [*b.CFLAGS, *MP_FLAGS[:2], *model], True))
    if flex:
        jobs.append((MEM_PARAM, objdir / "mem_param.o", [*b.CFLAGS, f"-DFLEX_MIB={flex}"], True))
    for src in MP_SOURCES:
        obj = mpdir / ("mp_" + src.parent.name + "_" + src.stem + ".o")
        fresh = obj.exists() and obj.stat().st_mtime > max(src.stat().st_mtime, config)
        jobs.append((src, obj, [*b.CFLAGS, *MP_FLAGS], not fresh))
    running = []
    for src, obj, flags, needed in jobs:
        if not needed:
            continue
        running.append((src, subprocess.Popen([str(b.ZIG), "cc", *map(str, flags), str(src), "-o", str(obj)], env=b.ENV)))
        if len(running) >= 8:
            for s, p in running:
                if p.wait():
                    sys.exit(f"compile failed: {s}")
            running = []
    for s, p in running:
        if p.wait():
            sys.exit(f"compile failed: {s}")
    return [obj for _, obj, _, _ in jobs]


def fix_gp4_dirs():
    """create-gp4 writes a fixed folder list; the package needs the real one (assets/py/tkinter...)."""
    gp4 = PKGDIR / "pkg.gp4"
    text = gp4.read_text(encoding="utf-8")
    start, end = text.index("<rootdir>"), text.index("</rootdir>") + len("</rootdir>")

    def tree(d, depth):
        out = ""
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            inner = tree(sub, depth + 1)
            pad = "\t" * depth
            out += f'{pad}<dir targ_name="{sub.name}">\n{inner}{pad}</dir>\n' if inner else f'{pad}<dir targ_name="{sub.name}" />\n'
        return out
    text = text[:start] + "<rootdir>\n" + tree(PKGDIR, 2) + "\t</rootdir>" + text[end:]
    gp4.write_text(text, encoding="utf-8")


def writable_loads(path):
    """The writable PT_LOAD program headers of an ELF file, as (vaddr, memsz) pairs."""
    data = path.read_bytes()
    phoff, = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    loads = []
    for i in range(phnum):
        kind, flags, _, vaddr, _, _, memsz, _ = struct.unpack_from("<IIQQQQQQ", data, phoff + i * phentsize)
        if kind == 1 and flags & 2:   # PT_LOAD, PF_W
            loads.append((vaddr, memsz))
    return loads


def elf_symbols(d):
    """Section headers by name and symbol values by name of a linked ELF (bytes)."""
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]

    def name(off, sec):
        s = d[sec[4] + off:]
        return s[:s.index(b"\0")].decode()
    by_name = {name(s[0], secs[shstrndx]): s for s in secs}
    syms = {}
    for s in secs:
        if s[1] == 2:   # SHT_SYMTAB
            for j in range(s[5] // 24):
                n, _, _, _, value, _ = struct.unpack_from("<IBBHQQ", d, s[4] + j * 24)
                syms[name(n, secs[s[6]])] = value
    return by_name, syms


def patch_mem_param(elf, flex=FLEX_MIB):
    """_sceProcessParam->mem_param (+0x40) is filled by one R_X86_64_RELATIVE relocation that points at crt1.o's
    _sceKernelMemParam, a struct of nulls: point it at chat/mem/mem_param.c's garlic_mem_param instead."""
    d = bytearray(elf.read_bytes())
    secs, syms = elf_symbols(d)
    target, mine, old = syms["_sceProcessParam"] + 0x40, syms["garlic_mem_param"], syms["_sceKernelMemParam"]
    rela = secs[".rela.dyn"]
    hits = []
    for j in range(rela[5] // 24):
        o = rela[4] + j * 24
        off, info, addend = struct.unpack_from("<QQq", d, o)
        if off == target:
            if info & 0xFFFFFFFF != 8 or addend != old:   # R_X86_64_RELATIVE to the null struct
                sys.exit(f"mem_param: unexpected relocation at _sceProcessParam+0x40 ({info:#x}, {addend:#x})")
            struct.pack_into("<q", d, o + 16, mine)
            hits.append(o)
    if len(hits) != 1:
        sys.exit(f"mem_param: {len(hits)} relocations of _sceProcessParam+0x40 (expected 1)")
    elf.write_bytes(d)
    print(f"mem_param: {flex} MiB flexible + extended memory 1 and 2 (_sceProcessParam+0x40 -> {mine:#x}, was {old:#x})")


# RELRO_NOTE: the toolchain's create-fself rounds the size of the relocation read-only data (GNU_RELRO) wrongly.
# When that size, modulo 32 KiB, is between 1 byte and 16 KiB, it writes the data segment into eboot.bin twice, and
# the console refuses to start the program at all (CE-41839-5, before main, so no log). The size grows with the
# pointer tables (texts, keyboards), so it can cross that line on any change. When the first link hits it, the
# program is linked again with 16 KiB more of that data, which moves the size out of the bad range.
RELRO_PAD = "__attribute__((used, section(\".data.rel.ro\"))) static const char relro_pad[0x4000] = {1};\n"


def link_and_sign(objs, flex=FLEX_MIB, eboot="eboot.bin", stem="ps4ai"):
    """ps4ai.elf and eboot.bin (stem.elf and eboot) from the objects, with exactly one writable segment in the signed
    program."""
    elf, oelf = OUT / f"{stem}.elf", OUT / f"{stem}.oelf"
    pad = OUT / "obj" / "relro_pad.o"
    for extra in ([], [pad]):
        if extra:
            src = OUT / "obj" / "relro_pad.c"
            src.write_text(RELRO_PAD, encoding="utf-8")
            b.run([b.ZIG, "cc", *b.CFLAGS, src, "-o", pad])
        # --strip-debug: the toolchain's libraries carry debug sections with the folders they were built in
        b.run([b.ZIG, "ld.lld", "-m", "elf_x86_64", "-pie", "--script", b.OO / "link.x", "--eh-frame-hdr",
               "--strip-debug", *objs, *extra, "-L", b.OO / "lib", *LIBS, b.OO / "lib" / "crt1.o", "-o", elf])
        if flex:
            patch_mem_param(elf, flex)
        # run in the ELF's folder with bare names: create-fself writes the input's name into eboot.bin
        b.run([b.BIN / f"create-fself{b.EXE}", f"-in={elf.name}", f"-out={oelf.name}",
               f"--eboot={os.path.relpath(PKGDIR / eboot, OUT)}", "--paid", "0x3800000000000011"], cwd=OUT)
        loads = writable_loads(oelf)
        if len(loads) == 1:
            return
        print(f"create-fself wrote {len(loads)} writable segments; linking again (RELRO_NOTE)")
    sys.exit("eboot.bin still has more than one writable segment: the console would not start it")


def pad_body(sce_sys):
    """pic1.png with a text chunk that brings the package body without the PlayGo hashes to BODY_TARGET (BODY_NOTE)."""
    pic1 = sce_sys / "pic1.png"
    data = pic1.read_bytes()
    a16 = lambda n: (n + 15) // 16 * 16
    body = BODY_TABLES + a16((sce_sys / "icon0.png").stat().st_size) + a16(len(data))
    head = b"tEXt" + b"Comment\0"
    fill = BODY_TARGET - body - 12 - (len(head) - 4)
    if fill <= 0:
        return
    chunk = head + b" " * fill
    iend = data.rindex(b"IEND") - 4
    pic1.write_bytes(data[:iend] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk))
                     + data[iend:])


def main():
    b.PKGDIR = PKGDIR            # build.pkgtool() runs in this folder
    shutil.rmtree(PKGDIR, ignore_errors=True)
    (PKGDIR / "sce_sys" / "about").mkdir(parents=True)
    (PKGDIR / "sce_module").mkdir()
    shutil.copytree(ROOT / "chat" / "assets", PKGDIR / "assets",
                    ignore=shutil.ignore_patterns("__pycache__", *(NOT_27B if B27 else [])))
    # the 9B: kernels.bin (chat_lab.cl), model.idx, mtp.idx; the 4B: model.idx (its kernels.bin is chat/assets');
    # the 27B: kernels.bin (q27.cl), model.idx
    for f in (ROOT / "chat" / ("assets_4b" if "--4b" in sys.argv else "assets_27b" if B27 else "assets_9b")).iterdir():
        shutil.copy(f, PKGDIR / "assets" / f.name)
    if DUAL:   # the 27B's own files, where its program looks in this package (chat/main.c DUAL_ASSETS_27B)
        (PKGDIR / "assets" / "27b").mkdir()
        for f in (ROOT / "chat" / "assets_27b").iterdir():
            shutil.copy(f, PKGDIR / "assets" / "27b" / f.name)
        for name in DUAL_27B_SHARED:
            shutil.copy(ROOT / "chat" / "assets" / name, PKGDIR / "assets" / "27b" / name)
    if FULL:
        (PKGDIR / "models").mkdir()
        for name in FULL_MODELS:   # hard links: no second copy on the disk
            os.link(ROOT / "models" / name, PKGDIR / "models" / name)
    objs = compile_all()
    link_and_sign(objs)
    if DUAL:   # the 27B's program
        objs27 = compile_all(True, FLEX_MIB, True, OUT / "obj27")
        link_and_sign(objs27, FLEX_MIB, "eboot27.bin", "ps4ai27")
    sample = b.OO / "samples" / "hello_world"
    shutil.copy(sample / "sce_sys" / "about" / "right.sprx", PKGDIR / "sce_sys" / "about")
    shutil.copy(ROOT / "chat" / "sce_sys" / "icon0.png", PKGDIR / "sce_sys")
    shutil.copy(ROOT / "chat" / "sce_sys" / "pic1.png", PKGDIR / "sce_sys")
    if FULL:
        pad_body(PKGDIR / "sce_sys")
    for prx in (sample / "sce_module").glob("*.prx"):
        shutil.copy(prx, PKGDIR / "sce_module")
    sfo = "sce_sys/param.sfo"
    b.pkgtool("sfo_new", sfo)
    for key, typ, size, value in [("APP_TYPE", "Integer", 4, "1"), ("APP_VER", "Utf8", 8, VERSION),
                                  ("ATTRIBUTE", "Integer", 4, "8388608"), ("CATEGORY", "Utf8", 4, "gd"),
                                  ("CONTENT_ID", "Utf8", 48, CONTENT_ID), ("DOWNLOAD_DATA_SIZE", "Integer", 4, "0"),
                                  ("SYSTEM_VER", "Integer", 4, "0"), ("TITLE", "Utf8", 128, TITLE),
                                  ("TITLE_ID", "Utf8", 12, TITLE_ID), ("VERSION", "Utf8", 8, VERSION)]:
        b.pkgtool("sfo_setentry", sfo, key, "--type", typ, "--maxsize", str(size), "--value", value)
    files = ["eboot.bin", *(["eboot27.bin"] if DUAL else []), sfo, "sce_sys/about/right.sprx", "sce_sys/icon0.png", "sce_sys/pic1.png"]
    files += [f"sce_module/{p.name}" for p in (PKGDIR / "sce_module").glob("*.prx")]
    files += [p.relative_to(PKGDIR).as_posix() for p in sorted((PKGDIR / "assets").rglob("*")) if p.is_file()]
    if FULL:
        files += [f"models/{name}" for name in FULL_MODELS]
    b.run([b.BIN / f"create-gp4{b.EXE}", "-out", "pkg.gp4", f"--content-id={CONTENT_ID}", "--files", " ".join(files)],
          cwd=PKGDIR)
    fix_gp4_dirs()
    b.pkgtool("pkg_build", "pkg.gp4", str(OUT))
    pkg = OUT / f"{CONTENT_ID}.pkg"
    print("built", pkg, pkg.stat().st_size, "bytes")
    if "--upload" in sys.argv:
        ftp = b.ps4_ftp()
        with open(pkg, "rb") as f:
            ftp.storbinary(f"STOR {REMOTE}", f, blocksize=1 << 20)
        print(f"uploaded to {REMOTE}")
        ftp.quit()


if __name__ == "__main__":
    main()
