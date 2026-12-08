# -*- coding: utf-8 -*-
r"""
debug_capture.py -- run a program under the Windows debug API and record exactly how it ends (261208).

Why: diagnostic sessions of the scanner program died within two seconds of the scan start and left
nothing behind -- the built-in unhandled-exception filter never ran (no dump, no marker) and Windows
Error Reporting is disabled on this machine. So it was not an ordinary access violation; the candidates
(terminate / fast-fail / stack overflow / a plain exit) can only be told apart from outside the process.

What it does:
  - starts <exe> [args...] with DEBUG_ONLY_THIS_PROCESS (inheriting this process's environment and
    console), cwd = the exe's folder
  - passes every first-chance exception on to the program (its own handlers keep working; C++ exceptions
    are first-chance SEH exceptions -- swallowing them would CAUSE terminate)
  - on an unhandled (second-chance) exception: writes a minidump, resolves the faulting address and the
    candidate return addresses on the faulting thread's stack to module!function [file:line] (PDB),
    decodes the type of an uncaught C++ exception, then lets the process die as it would have
  - on process exit: records the exit code and the timing
  - if THIS tool fails, it detaches and leaves the program running unharmed (never kills it)
  - the report is written line by line, so whatever was seen survives even then

Result: <out_dir>\capture_<stamp>.txt  (+ crash_<stamp>.dmp when there was an unhandled exception)

Usage:   python debug_capture.py <exe> [arg ...] [--out <dir>] [--dump-type 0xNNNN] [--dbghelp <dll path>]
Needs 64-bit Python (standard library only). Uses dbghelp.dll from System32 for the dump and symbols.
Note: the dump is written WITHOUT the exception stream on purpose -- with it, dbghelp 10.0.19041 and
10.0.22551 crash internally (access violation reading -1) whoever owns the pointers; the exception is
recorded in the report instead, and the dump still holds every thread's context and stack.
"""
import ctypes
import ctypes.wintypes as wt
import os
import struct
import sys
import time
import traceback

assert struct.calcsize("P") == 8, "needs 64-bit Python"
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
dbg = ctypes.WinDLL("dbghelp", use_last_error=True)

HANDLE, DWORD = wt.HANDLE, wt.DWORD
PVOID, ULONG64 = ctypes.c_void_p, ctypes.c_ulonglong

# ---------------------------------------------------------------- structures
class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR), ("lpTitle", wt.LPWSTR),
                ("dwX", DWORD), ("dwY", DWORD), ("dwXSize", DWORD), ("dwYSize", DWORD),
                ("dwXCountChars", DWORD), ("dwYCountChars", DWORD), ("dwFillAttribute", DWORD),
                ("dwFlags", DWORD), ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD),
                ("lpReserved2", PVOID), ("hStdInput", HANDLE), ("hStdOutput", HANDLE), ("hStdError", HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", HANDLE), ("hThread", HANDLE), ("dwProcessId", DWORD), ("dwThreadId", DWORD)]


class EXCEPTION_RECORD(ctypes.Structure):
    pass


EXCEPTION_RECORD._fields_ = [("ExceptionCode", DWORD), ("ExceptionFlags", DWORD),
                             ("ExceptionRecord", ctypes.POINTER(EXCEPTION_RECORD)),
                             ("ExceptionAddress", PVOID), ("NumberParameters", DWORD), ("_pad", DWORD),
                             ("ExceptionInformation", ULONG64 * 15)]


class EXCEPTION_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("ExceptionRecord", EXCEPTION_RECORD), ("dwFirstChance", DWORD)]


class CREATE_THREAD_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("hThread", HANDLE), ("lpThreadLocalBase", PVOID), ("lpStartAddress", PVOID)]


class CREATE_PROCESS_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("hFile", HANDLE), ("hProcess", HANDLE), ("hThread", HANDLE), ("lpBaseOfImage", PVOID),
                ("dwDebugInfoFileOffset", DWORD), ("nDebugInfoSize", DWORD), ("lpThreadLocalBase", PVOID),
                ("lpStartAddress", PVOID), ("lpImageName", PVOID), ("fUnicode", wt.WORD)]


class EXIT_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("dwExitCode", DWORD)]


class LOAD_DLL_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("hFile", HANDLE), ("lpBaseOfDll", PVOID), ("dwDebugInfoFileOffset", DWORD),
                ("nDebugInfoSize", DWORD), ("lpImageName", PVOID), ("fUnicode", wt.WORD)]


class UNLOAD_DLL_DEBUG_INFO(ctypes.Structure):
    _fields_ = [("lpBaseOfDll", PVOID)]


class OUTPUT_DEBUG_STRING_INFO(ctypes.Structure):
    _fields_ = [("lpDebugStringData", PVOID), ("fUnicode", wt.WORD), ("nDebugStringLength", wt.WORD)]


class RIP_INFO(ctypes.Structure):
    _fields_ = [("dwError", DWORD), ("dwType", DWORD)]


class DEBUG_EVENT_U(ctypes.Union):
    _fields_ = [("Exception", EXCEPTION_DEBUG_INFO), ("CreateThread", CREATE_THREAD_DEBUG_INFO),
                ("CreateProcessInfo", CREATE_PROCESS_DEBUG_INFO), ("ExitThread", EXIT_DEBUG_INFO),
                ("ExitProcess", EXIT_DEBUG_INFO), ("LoadDll", LOAD_DLL_DEBUG_INFO),
                ("UnloadDll", UNLOAD_DLL_DEBUG_INFO), ("DebugString", OUTPUT_DEBUG_STRING_INFO),
                ("RipInfo", RIP_INFO)]


class DEBUG_EVENT(ctypes.Structure):
    _fields_ = [("dwDebugEventCode", DWORD), ("dwProcessId", DWORD), ("dwThreadId", DWORD), ("u", DEBUG_EVENT_U)]


class SYMBOL_INFOW(ctypes.Structure):
    _fields_ = [("SizeOfStruct", DWORD), ("TypeIndex", DWORD), ("Reserved", ULONG64 * 2), ("Index", DWORD),
                ("Size", DWORD), ("ModBase", ULONG64), ("Flags", DWORD), ("Value", ULONG64),
                ("Address", ULONG64), ("Register", DWORD), ("Scope", DWORD), ("Tag", DWORD),
                ("NameLen", DWORD), ("MaxNameLen", DWORD), ("Name", ctypes.c_wchar * 1)]


class IMAGEHLP_LINEW64(ctypes.Structure):
    _fields_ = [("SizeOfStruct", DWORD), ("Key", PVOID), ("LineNumber", DWORD), ("FileName", wt.LPWSTR)]


assert ctypes.sizeof(DEBUG_EVENT) == 176, ctypes.sizeof(DEBUG_EVENT)
assert ctypes.sizeof(SYMBOL_INFOW) == 88 and ctypes.sizeof(IMAGEHLP_LINEW64) == 32

# ---------------------------------------------------------------- prototypes
k32.CreateProcessW.argtypes = [wt.LPCWSTR, wt.LPWSTR, PVOID, PVOID, wt.BOOL, DWORD, PVOID, wt.LPCWSTR,
                               ctypes.POINTER(STARTUPINFOW), ctypes.POINTER(PROCESS_INFORMATION)]
k32.WaitForDebugEvent.argtypes = [ctypes.POINTER(DEBUG_EVENT), DWORD]
k32.ContinueDebugEvent.argtypes = [DWORD, DWORD, DWORD]
k32.ReadProcessMemory.argtypes = [HANDLE, PVOID, PVOID, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
k32.GetThreadContext.argtypes = [HANDLE, PVOID]
k32.GetFinalPathNameByHandleW.argtypes = [HANDLE, wt.LPWSTR, DWORD, DWORD]
k32.CloseHandle.argtypes = [HANDLE]
k32.TerminateProcess.argtypes = [HANDLE, wt.UINT]
k32.DebugActiveProcessStop.argtypes = [DWORD]
k32.CreateFileW.argtypes = [wt.LPCWSTR, DWORD, DWORD, PVOID, DWORD, DWORD, HANDLE]
k32.CreateFileW.restype = HANDLE
dbg.MiniDumpWriteDump.argtypes = [HANDLE, DWORD, HANDLE, DWORD, PVOID, PVOID, PVOID]
dbg.SymInitializeW.argtypes = [HANDLE, wt.LPCWSTR, wt.BOOL]
dbg.SymFromAddrW.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(SYMBOL_INFOW)]
dbg.SymGetLineFromAddrW64.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(IMAGEHLP_LINEW64)]

DBG_CONTINUE, DBG_EXCEPTION_NOT_HANDLED = 0x00010002, 0x80010001
STATUS_NAMES = {0xC0000005: "ACCESS VIOLATION", 0xC0000409: "FAST_FAIL (terminate / stack cookie / noexcept / invalid parameter)",
                0xC00000FD: "STACK OVERFLOW", 0xE06D7363: "C++ exception", 0xC000001D: "ILLEGAL INSTRUCTION",
                0xC0000094: "INTEGER DIVIDE BY ZERO", 0xC0000096: "PRIVILEGED INSTRUCTION",
                0x80000003: "BREAKPOINT", 0x4000001F: "WX86 BREAKPOINT", 0x80000004: "SINGLE STEP",
                0xC0000008: "INVALID HANDLE", 0xC0000135: "DLL NOT FOUND", 0xC0000139: "ENTRY POINT NOT FOUND",
                0xC000007B: "BAD IMAGE FORMAT", 0x40010004: "terminated by another process (TerminateProcess)",
                0xC0000142: "DLL INITIALIZATION FAILED", 0xC0000026: "INVALID DISPOSITION"}
MINIDUMP_TYPE = 0x0000 | 0x0001 | 0x0020 | 0x0040 | 0x1000   # Normal|DataSegs|UnloadedModules|IndirectMem|ThreadInfo


# ---------------------------------------------------------------- helpers
def module_of(addr, modules):
    best = None
    for base, (path, size) in modules.items():
        if base <= addr < base + size and (best is None or base > best[0]):
            best = (base, path)
    return best


def read_mem(hProcess, addr, n):
    """n bytes of the target's memory or None (partial reads rejected)."""
    buf = ctypes.create_string_buffer(n)
    got = ctypes.c_size_t(0)
    if not k32.ReadProcessMemory(hProcess, addr, buf, n, ctypes.byref(got)) or got.value != n:
        return None
    return buf.raw


def image_size(hProcess, base):
    """SizeOfImage of a mapped PE: read the headers from the (suspended) process."""
    try:
        hdr = read_mem(hProcess, base, 4096)
        if not hdr:
            return 0x10000000
        e_lfanew = struct.unpack_from("<I", hdr, 0x3C)[0]
        if e_lfanew + 24 + 60 > len(hdr):
            return 0x10000000
        return struct.unpack_from("<I", hdr, e_lfanew + 24 + 56)[0]      # OptionalHeader64.SizeOfImage
    except Exception:
        return 0x10000000


def msvc_string(hProcess, addr):
    """An MSVC std::string at addr -> its text, or None if it does not look like one."""
    hdr = read_mem(hProcess, addr, 32)
    if not hdr:
        return None
    size = struct.unpack_from("<Q", hdr, 16)[0]
    if size >= 16:
        ptr = struct.unpack_from("<Q", hdr, 0)[0]
        if ptr == 0:
            return None
        raw = read_mem(hProcess, ptr, min(size, 400))
    else:
        raw = hdr[:size]
    if not raw:
        return None
    try:
        text = raw.split(b"\x00")[0].decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text or sum(1 for c in text if ord(c) < 32 and c not in "\t\n\r") > len(text) // 8:
        return None
    return text


def describe_cxx_exception(hProcess, params, modules):
    """Uncaught C++ exception (0xE06D7363): parameters are magic, object address, throw-info."""
    if len(params) < 3 or params[0] != 0x19930520:
        return []
    out = []
    obj, ti_addr = params[1], params[2]
    # where the throw info lives: on x64 it is usually an absolute address, in dumps often a module RVA
    tries = []
    m = module_of(ti_addr, modules)
    if m:
        tries.append((ti_addr, m[0], m[1]))
    for base, (path, size) in modules.items():
        if ti_addr < size:
            tries.append((base + ti_addr, base, path))
    for ti, base, path in tries:
        info = read_mem(hProcess, ti, 16)
        if not info:
            continue
        arr_rva = struct.unpack_from("<I", info, 12)[0]
        if not 0 < arr_rva < 0x10000000:
            continue
        arr = read_mem(hProcess, base + arr_rva, 12)
        if not arr or not 1 <= struct.unpack_from("<I", arr, 0)[0] <= 64:
            continue
        ct = read_mem(hProcess, base + struct.unpack_from("<I", arr, 4)[0], 20)
        if not ct:
            continue
        td = read_mem(hProcess, base + struct.unpack_from("<I", ct, 4)[0], 16 + 300)
        if not td:
            continue
        name = td[16:].split(b"\x00")[0].decode("latin1")
        if name.startswith(".?A"):
            out.append("    C++ exception type: %s   (thrown from %s)" % (name, os.path.basename(path)))
            break
    if not out:
        out.append("    (C++ exception; type not decoded: info 0x%X, object 0x%X)" % (ti_addr, obj))
    for off in range(8, 264, 8):                          # text fields carried by the object (what()/file/func/msg)
        s = msvc_string(hProcess, obj + off)
        if s:
            out.append("    object+%-3d \"%s\"" % (off, s.replace("\n", "\\n")[:300]))
    return out


def subprocess_cmdline(args):
    return " ".join('"%s"' % a if ("" == a or " " in a or "\t" in a) else a for a in args)


# ---------------------------------------------------------------- main
def main(argv):
    # tool options (removed from the program's own arguments)
    dump_type, dbghelp, out_dir = MINIDUMP_TYPE, None, None
    args = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out":
            out_dir, i = argv[i + 1], i + 2
        elif a == "--dump-type":
            dump_type, i = int(argv[i + 1], 0), i + 2
        elif a == "--dbghelp":
            dbghelp, i = argv[i + 1], i + 2
        else:
            args.append(a)
            i += 1
    if not args:
        print(__doc__)
        return 2
    if out_dir is None:
        out_dir = os.path.join(os.environ.get("TEMP", "."), "opencode", "tv_diag")
    dbgx = ctypes.WinDLL(dbghelp, use_last_error=True) if dbghelp else dbg
    dbgx.MiniDumpWriteDump.argtypes = [HANDLE, DWORD, HANDLE, DWORD, PVOID, PVOID, PVOID]
    dbgx.SymInitializeW.argtypes = [HANDLE, wt.LPCWSTR, wt.BOOL]
    dbgx.SymFromAddrW.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(SYMBOL_INFOW)]
    dbgx.SymGetLineFromAddrW64.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(IMAGEHLP_LINEW64)]

    exe = os.path.abspath(args[0])
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + "_%03d" % int((time.time() % 1) * 1000)
    report = os.path.join(out_dir, "capture_%s.txt" % stamp)
    rep = open(report, "w", encoding="utf-8")          # written line by line: survives if this tool dies

    def say(s=""):
        try:
            print(s, flush=True)
        except Exception:
            pass
        rep.write(s + "\n")
        rep.flush()

    say("debug_capture  %s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    say("program: %s %s" % (exe, " ".join(args[1:])))
    say("environment: " + "  ".join("%s=%s" % (k, v) for k, v in sorted(os.environ.items()) if k.startswith("JMW_")))

    si = STARTUPINFOW()
    si.cb = ctypes.sizeof(si)
    pi = PROCESS_INFORMATION()
    cmd = ctypes.create_unicode_buffer(subprocess_cmdline(args))
    t0 = time.time()
    ok = k32.CreateProcessW(exe, cmd, None, None, True, 0x00000002, None,   # DEBUG_ONLY_THIS_PROCESS
                            os.path.dirname(exe), ctypes.byref(si), ctypes.byref(pi))
    if not ok:
        say("CreateProcess failed, error %d" % ctypes.get_last_error())
        rep.close()
        print("report: %s" % report)
        return 2
    hProcess = pi.hProcess
    pid = pi.dwProcessId
    modules = {}            # base -> (path, size)
    threads = {}            # tid -> (handle, created-at, start address)
    order = []              # (tid, created-at, start address) in creation order
    first_chance = {}
    exit_code = None
    captured = False
    pending = None          # the debug event still to be continued: (pid, tid, status)
    say("started pid %d  (waiting; the program window is yours to use)" % pid)

    def resolve_factory():
        """symbols: the process is alive and suspended -> resolve against its loaded modules"""
        if "resolve" in globals():
            return resolve
        try:
            dbgx.SymInitializeW(hProcess, None, True)
        except OSError as e:
            say("    SymInitializeW raised %s" % e)
        sym_buf = ctypes.create_string_buffer(ctypes.sizeof(SYMBOL_INFOW) + 8192)
        sym = ctypes.cast(sym_buf, ctypes.POINTER(SYMBOL_INFOW))
        sym.contents.SizeOfStruct = ctypes.sizeof(SYMBOL_INFOW)
        sym.contents.MaxNameLen = 4000
        name_off = SYMBOL_INFOW.Name.offset

        def resolve(a):
            m = module_of(a, modules)
            mod = os.path.basename(m[1]) if m else "?"
            off = a - m[0] if m else a
            disp = ULONG64(0)
            name = line = ""
            try:
                if dbgx.SymFromAddrW(hProcess, a, ctypes.byref(disp), sym):
                    # only a real symbol: dbghelp otherwise reports the nearest export, however far away
                    if sym.contents.NameLen >= 2 and disp.value < 0x8000:
                        name = "!%s+0x%x" % (ctypes.wstring_at(ctypes.addressof(sym_buf) + name_off,
                                                                sym.contents.NameLen), disp.value)
                        ln = IMAGEHLP_LINEW64()
                        ln.SizeOfStruct = 32
                        if dbgx.SymGetLineFromAddrW64(hProcess, a, ctypes.byref(disp), ctypes.byref(ln)) and ln.FileName:
                            line = "  [%s:%d]" % (os.path.basename(ln.FileName), ln.LineNumber)
            except OSError:
                pass
            return "%s+0x%x%s%s" % (mod, off, name, line)
        return resolve

    def thread_report(tid, title, rows):
        """where a thread is and which code addresses sit on its stack (at a debug event: the thread is stopped)"""
        ctx = ctypes.create_string_buffer(1232 + 16)
        caddr = (ctypes.addressof(ctx) + 15) & ~15
        ctypes.c_uint32.from_address(caddr + 0x30).value = 0x10000B   # CONTEXT_AMD64 | CONTROL | INTEGER
        hThread = threads.get(tid, (None,))[0]
        if not hThread:
            say("    %s: thread %d is unknown to the debugger (no handle)" % (title, tid))
            return
        k32.GetThreadContext(hThread, caddr)
        rsp = ctypes.c_uint64.from_address(caddr + 0x98).value
        rip = ctypes.c_uint64.from_address(caddr + 0xF8).value
        resolve = resolve_factory()
        say("    %s: thread %d at 0x%016X  %s" % (title, tid, rip, resolve(rip)))
        buf = ctypes.create_string_buffer(65536)
        got = 0
        while got < 65536:                     # page by page: the stack ends somewhere above rsp
            page = ctypes.create_string_buffer(4096)
            n = ctypes.c_size_t(0)
            if not k32.ReadProcessMemory(hProcess, rsp + got, page, 4096, ctypes.byref(n)) or n.value == 0:
                break
            ctypes.memmove(ctypes.addressof(buf) + got, page, n.value)
            got += n.value
        shown = 0
        say("    candidate return addresses on its stack (top = most recent; stale values possible; %d KB read):" % (got // 1024))
        for k in range(0, got - 7, 8):
            v = struct.unpack_from("<Q", buf, k)[0]
            if module_of(v, modules):
                say("      rsp+0x%04x  0x%016X  %s" % (k, v, resolve(v - 1)))
                shown += 1
                if shown >= rows:
                    break
        if not shown:
            say("      (no code addresses found on the stack)")

    def write_dump(name):
        dump = os.path.join(out_dir, "%s_%s.dmp" % (name, stamp))
        hf = k32.CreateFileW(dump, 0x40000000, 0, None, 2, 0x80, None)
        dok = False
        for dtype in (dump_type, 0x0000):
            try:
                dok = bool(dbgx.MiniDumpWriteDump(hProcess, pid, hf, dtype, None, None, None))
                if dok:
                    break
                say("    MiniDumpWriteDump(type 0x%04X) returned FALSE, error %d -- retrying smaller"
                    % (dtype, ctypes.get_last_error()))
            except OSError as e:
                dok = False
                say("    MiniDumpWriteDump(type 0x%04X) raised %s -- retrying smaller" % (dtype, e))
        k32.CloseHandle(hf)
        say("    minidump (all threads, no exception stream): %s (%s, %d bytes)"
            % (dump, "ok" if dok else "FAILED", os.path.getsize(dump) if os.path.exists(dump) else 0))

    def cxx_exception_lines(tid, rec):
        info = list(rec.ExceptionInformation)[:rec.NumberParameters]
        for s in describe_cxx_exception(hProcess, info, modules):
            say(s)
        return info

    def on_unhandled(tid, rec):
        status = DBG_EXCEPTION_NOT_HANDLED             # let it die exactly as it would have
        exc = rec.ExceptionCode
        say("")
        say("*** UNHANDLED exception 0x%08X (%s)  thread %d  at %.3f s after start  (flags 0x%X)"
            % (exc, STATUS_NAMES.get(exc, "?"), tid, time.time() - t0, rec.ExceptionFlags))
        info = list(rec.ExceptionInformation)[:rec.NumberParameters]
        if exc == 0xC0000005 and len(info) >= 2:
            say("    %s address 0x%016X" % ("write to" if info[0] == 1 else "read from" if info[0] == 0 else "execute at", info[1]))
        elif exc == 0xC0000409 and info:
            say("    fast-fail code %d" % info[0])
        elif exc == 0xE06D7363:
            cxx_exception_lines(tid, rec)
        write_dump("crash")
        thread_report(tid, "faulting instruction", 60)
        if rec.ExceptionFlags & 0x1:
            say("    (non-continuable exception; recorded at %.3f s, handing it back to the system)" % (time.time() - t0))
        return status

    def on_first_chance_cxx(tid, rec):
        """A C++ exception thrown somewhere. Normally something catches it; if nothing does, the process dies
        with exit code 3 and no second-chance event -- so record type and thrower now, while we can."""
        n = first_chance.get(0xE06D7363, 0)
        say("")
        say("  C++ exception #%d thrown on thread %d at %.3f s  (left to the program; the process dies with exit code 3 if nothing catches it)"
            % (n, tid, time.time() - t0))
        cxx_exception_lines(tid, rec)
        thread_report(tid, "thrown at", 30)
        if n <= 2:
            write_dump("cxxthrow%d" % n)

    tool_failed = False
    try:
        ev = DEBUG_EVENT()
        while True:
            if not k32.WaitForDebugEvent(ctypes.byref(ev), 0xFFFFFFFF):
                say("WaitForDebugEvent failed, error %d" % ctypes.get_last_error())
                break
            code, tid = ev.dwDebugEventCode, ev.dwThreadId
            status = DBG_CONTINUE
            done = False
            if code == 1:                                     # EXCEPTION_DEBUG_EVENT
                rec = ev.u.Exception.ExceptionRecord
                exc, first = rec.ExceptionCode, ev.u.Exception.dwFirstChance != 0
                if first and exc in (0x80000003, 0x4000001F, 0x80000004):
                    status = DBG_CONTINUE                      # debugger breakpoints (process/thread start)
                elif first and exc == 0xC0000008:
                    # "invalid handle" is raised ONLY when a debugger is present (CloseHandle on a bad handle);
                    # without one the call just fails -- swallowing it keeps the run faithful to a normal run
                    first_chance[exc] = first_chance.get(exc, 0) + 1
                    status = DBG_CONTINUE
                elif first:
                    first_chance[exc] = first_chance.get(exc, 0) + 1
                    if exc == 0xE06D7363 and first_chance[exc] <= 6:
                        on_first_chance_cxx(tid, rec)
                    elif first_chance[exc] <= 3:
                        say("  first-chance exception 0x%08X (%s) at 0x%X, thread %d  -> left to the program"
                            % (exc, STATUS_NAMES.get(exc, "?"), rec.ExceptionAddress or 0, tid))
                    status = DBG_EXCEPTION_NOT_HANDLED        # the program's own SEH/C++/VEH handlers must run
                elif captured:
                    # a later second-chance event: non-continuable exceptions are re-delivered until the debugger
                    # swallows them. End the process with the exception's own code.
                    say("    second-chance event again at %.3f s: 0x%08X flags 0x%X thread %d -> process ended by the capture tool with the first code"
                        % (time.time() - t0, exc, rec.ExceptionFlags, tid))
                    k32.ContinueDebugEvent(pid, tid, DBG_CONTINUE)
                    pending = None
                    k32.TerminateProcess(hProcess, exc)
                    exit_code = exc
                    break
                else:
                    captured = True
                    status = on_unhandled(tid, rec)
            elif code == 3:                                   # CREATE_PROCESS_DEBUG_EVENT
                base = ev.u.CreateProcessInfo.lpBaseOfImage
                modules[base] = (exe, image_size(hProcess, base))
                threads[pi.dwThreadId] = (pi.hThread, time.time() - t0, ev.u.CreateProcessInfo.lpStartAddress)
                order.append((pi.dwThreadId, threads[pi.dwThreadId][1], ev.u.CreateProcessInfo.lpStartAddress))
                if ev.u.CreateProcessInfo.hFile:
                    k32.CloseHandle(ev.u.CreateProcessInfo.hFile)
            elif code == 6:                                   # LOAD_DLL_DEBUG_EVENT
                hFile, base = ev.u.LoadDll.hFile, ev.u.LoadDll.lpBaseOfDll
                path = "?"
                if hFile:
                    nb = ctypes.create_unicode_buffer(1024)
                    n = k32.GetFinalPathNameByHandleW(hFile, nb, 1024, 0)
                    if 0 < n < 1024:
                        path = nb.value
                    k32.CloseHandle(hFile)
                modules[base] = (path, image_size(hProcess, base))
            elif code == 7:                                   # UNLOAD_DLL_DEBUG_EVENT
                modules.pop(ev.u.UnloadDll.lpBaseOfDll, None)
            elif code == 2:                                   # CREATE_THREAD_DEBUG_EVENT
                threads[tid] = (ev.u.CreateThread.hThread, time.time() - t0, ev.u.CreateThread.lpStartAddress)
                order.append((tid, threads[tid][1], ev.u.CreateThread.lpStartAddress))
            elif code == 4:                                   # EXIT_THREAD_DEBUG_EVENT
                th = threads.pop(tid, None)
                if th and th[0]:
                    k32.CloseHandle(th[0])
            elif code == 5:                                   # EXIT_PROCESS_DEBUG_EVENT
                exit_code = ev.u.ExitProcess.dwExitCode
                k32.ContinueDebugEvent(pid, tid, DBG_CONTINUE)
                pending = None
                break
            elif code == 9:                                   # RIP_INFO (system error)
                say("  system error event: %d / %d" % (ev.u.RipInfo.dwError, ev.u.RipInfo.dwType))
            pending = (pid, tid, status)
            k32.ContinueDebugEvent(pid, tid, status)
            pending = None
    except Exception:
        # THIS tool failed. It must not take the program down with it: continue the pending event, detach.
        tool_failed = True
        say("")
        say("*** THE CAPTURE TOOL ITSELF FAILED -- the trace below is about the tool, not about the program ***")
        for l in traceback.format_exc().splitlines():
            say("    " + l)
        try:
            if pending:
                k32.ContinueDebugEvent(*pending)
            if exit_code is None:
                k32.DebugActiveProcessStop(pid)
                say("    detached: the program keeps running without a debugger")
        except OSError as e:
            say("    detaching failed: %s" % e)

    say("")
    if exit_code is None:
        say("program status unknown (still running after the tool detached), %.1f s after start" % (time.time() - t0))
    else:
        say("process ended %.1f s after start, exit code 0x%08X (%d)%s" % (time.time() - t0, exit_code, exit_code,
                                                                            "  <- set by the exception" if captured else ""))
        if not captured:
            say("  %s" % ({3: "abort() -- typical of std::terminate (uncaught C++ exception, a joinable std::thread destroyed, a noexcept function that threw)",
                          0: "ExitProcess(0) / normal return from main",
                          0x40010004: "killed from outside (task manager / another process)"}.get(
                              exit_code, STATUS_NAMES.get(exit_code, "no exception was reported to the debugger before the exit"))))
    if first_chance:
        say("first-chance exceptions seen (handled by the program itself): " + ", ".join("0x%08X x%d" % kv for kv in sorted(first_chance.items())))
    say("modules loaded: %d   threads created: %d" % (len(modules), len(order)))
    say("threads created, the last 12 (id, created after start, start address's module):")
    for t, at, sa in order[-12:]:
        m = module_of(sa or 0, modules)
        say("    tid %-6d %8.3f s  start 0x%016X  %s" % (t, at, sa or 0, os.path.basename(m[1]) if m else "?"))
    if captured:
        say("the faulting thread is the one named in the 'UNHANDLED exception' line above")
    threads.pop(pi.dwThreadId, None)           # its handle is pi.hThread, closed just below
    if pi.hProcess:
        k32.CloseHandle(pi.hProcess)
    if pi.hThread:
        k32.CloseHandle(pi.hThread)
    for th in threads.values():
        if th[0]:
            k32.CloseHandle(th[0])
    rep.close()
    print("")
    print("report: %s" % report)
    return 1 if tool_failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
