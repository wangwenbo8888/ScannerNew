# -*- coding: utf-8 -*-
r"""debug_capture.py -- run a program under the Windows debug API and record exactly how it ends (261208).

Why: a diagnostic session of the scanner program crashed within two seconds of the scan start and left
nothing behind -- the built-in unhandled-exception filter never ran (no dump, no marker) and Windows
Error Reporting is disabled on this machine. So it was not an ordinary access violation; the candidates
(terminate / fast-fail / stack overflow / a plain exit) can only be told apart from outside the process.

What it does:
  - starts <exe> [args...] with DEBUG_ONLY_THIS_PROCESS (inheriting this process's environment and
    console), cwd = the exe's folder
  - passes every first-chance exception on to the program (its own handlers keep working; C++ exceptions
    are first-chance SEH exceptions -- swallowing them would CAUSE terminate)
  - on an unhandled (second-chance) exception: writes a minidump with the exception, resolves the
    faulting address and the candidate return addresses on the faulting thread's stack to
    module!function (source file:line when the PDB is found), then lets the process die as it would
  - on process exit: records the exit code and the timing
  - result: <out_dir>\capture_<stamp>.txt  (+ crash_<stamp>.dmp when there was an exception)

Usage:   python debug_capture.py <exe> [arg ...] [--out <dir>]
Needs 64-bit Python (standard library only). Uses dbghelp.dll from System32 for the dump and symbols.
"""
import ctypes
import ctypes.wintypes as wt
import os
import struct
import sys
import time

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


class EXCEPTION_POINTERS(ctypes.Structure):
    _fields_ = [("ExceptionRecord", ctypes.POINTER(EXCEPTION_RECORD)), ("ContextRecord", PVOID)]


class MINIDUMP_EXCEPTION_INFORMATION(ctypes.Structure):
    _fields_ = [("ThreadId", DWORD), ("ExceptionPointers", ctypes.POINTER(EXCEPTION_POINTERS)),
                ("ClientPointers", wt.BOOL)]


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
k32.CreateProcessW.restype = wt.BOOL
k32.WaitForDebugEvent.argtypes = [ctypes.POINTER(DEBUG_EVENT), DWORD]
k32.ContinueDebugEvent.argtypes = [DWORD, DWORD, DWORD]
k32.ReadProcessMemory.argtypes = [HANDLE, PVOID, PVOID, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
k32.GetThreadContext.argtypes = [HANDLE, PVOID]
k32.GetFinalPathNameByHandleW.argtypes = [HANDLE, wt.LPWSTR, DWORD, DWORD]
k32.CloseHandle.argtypes = [HANDLE]
k32.TerminateProcess.argtypes = [HANDLE, wt.UINT]
k32.CreateFileW.argtypes = [wt.LPCWSTR, DWORD, DWORD, PVOID, DWORD, DWORD, HANDLE]
k32.CreateFileW.restype = HANDLE
dbg.MiniDumpWriteDump.argtypes = [HANDLE, DWORD, HANDLE, DWORD, ctypes.POINTER(MINIDUMP_EXCEPTION_INFORMATION),
                                  PVOID, PVOID]
dbg.SymInitializeW.argtypes = [HANDLE, wt.LPCWSTR, wt.BOOL]
dbg.SymFromAddrW.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(SYMBOL_INFOW)]
dbg.SymGetLineFromAddrW64.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(IMAGEHLP_LINEW64)]

DBG_CONTINUE, DBG_EXCEPTION_NOT_HANDLED = 0x00010002, 0x80010001
STATUS_NAMES = {0xC0000005: "ACCESS VIOLATION", 0xC0000409: "FAST_FAIL (stack cookie / noexcept / invalid parameter / terminate)",
                0xC00000FD: "STACK OVERFLOW", 0xE06D7363: "C++ exception", 0xC000001D: "ILLEGAL INSTRUCTION",
                0xC0000094: "INTEGER DIVIDE BY ZERO", 0xC0000096: "PRIVILEGED INSTRUCTION",
                0x80000003: "BREAKPOINT", 0x4000001F: "WX86 BREAKPOINT", 0x80000004: "SINGLE STEP",
                0xC0000008: "INVALID HANDLE", 0xC0000135: "DLL NOT FOUND", 0xC0000139: "ENTRY POINT NOT FOUND",
                0xC000007B: "BAD IMAGE FORMAT", 0x40010004: "terminated by another process (TerminateProcess)",
                0xC0000142: "DLL INITIALIZATION FAILED"}
MINIDUMP_TYPE = 0x0000 | 0x0001 | 0x0020 | 0x0040 | 0x1000   # Normal|DataSegs|UnloadedModules|IndirectMem|ThreadInfo
EXCEPTION_NONCONTINUABLE = 0x1


def module_of(addr, modules):
    best = None
    for base, (path, size) in modules.items():
        if base <= addr < base + size and (best is None or base > best[0]):
            best = (base, path)
    return best


def image_size(hProcess, base):
    """SizeOfImage of a mapped PE: read the headers from the (suspended) process."""
    try:
        hdr = ctypes.create_string_buffer(4096)
        got = ctypes.c_size_t(0)
        if not k32.ReadProcessMemory(hProcess, base, hdr, 4096, ctypes.byref(got)) or got.value < 0x40:
            return 0x10000000
        e_lfanew = struct.unpack_from("<I", hdr, 0x3C)[0]
        if e_lfanew + 24 + 60 > got.value:
            return 0x10000000
        return struct.unpack_from("<I", hdr, e_lfanew + 24 + 56)[0]      # OptionalHeader64.SizeOfImage
    except Exception:
        return 0x10000000


def read_mem(hProcess, addr, n):
    """n bytes of the target's memory or None (partial reads rejected)."""
    buf = ctypes.create_string_buffer(n)
    got = ctypes.c_size_t(0)
    if not k32.ReadProcessMemory(hProcess, addr, buf, n, ctypes.byref(got)) or got.value != n:
        return None
    return buf.raw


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
    """Uncaught C++ exception (0xE06D7363): parameters are magic, object address, throw-info RVA."""
    if len(params) < 3 or params[0] != 0x19930520:
        return []
    out = []
    obj = params[1]
    ti_addr = params[2]
    # where the throw info lives: on x64 it is usually an absolute address, in dumps often a module RVA
    tries = []
    m = module_of(ti_addr, modules)
    if m:
        tries.append((ti_addr, m[0], m[1]))
    for base, (path, size) in modules.items():
        if ti_addr < size:
            tries.append((base + ti_addr, base, path))
    for ti_addr2, base, path in tries:
        ti = read_mem(hProcess, ti_addr2, 16)
        if not ti:
            continue
        arr_rva = struct.unpack_from("<I", ti, 12)[0]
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
        out.append("    (C++ exception; type not decoded: info 0x%X, object 0x%X)" % (params[2], obj))
    for off in range(8, 264, 8):                          # text fields carried by the object (what()/file/func/msg)
        s = msvc_string(hProcess, obj + off)
        if s:
            out.append("    object+%-3d \"%s\"" % (off, s.replace("\n", "\\n")[:300]))
    return out


def main(argv):
    # tool options (removed from the program's own arguments)
    opts = {"dump-type": MINIDUMP_TYPE, "dbghelp": None}
    rest = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out":
            out_dir = argv[i + 1]
            i += 2
        elif a == "--dump-type":
            opts["dump-type"] = int(argv[i + 1], 0)
            i += 2
        elif a == "--dbghelp":
            opts["dbghelp"] = argv[i + 1]
            i += 2
        else:
            rest.append(a)
            i += 1
    try:
        out_dir
    except NameError:
        out_dir = os.path.join(os.environ.get("TEMP", "."), "opencode", "tv_diag")
    args = rest
    if not args:
        print(__doc__)
        print("tool options: --out <dir>  --dump-type 0xNNNN  --dbghelp <dll path>")
        return 2
    dbgx = ctypes.WinDLL(opts["dbghelp"], use_last_error=True) if opts["dbghelp"] else dbg
    dbgx.MiniDumpWriteDump.argtypes = [HANDLE, DWORD, HANDLE, DWORD, ctypes.POINTER(MINIDUMP_EXCEPTION_INFORMATION),
                                       PVOID, PVOID]
    dbgx.SymInitializeW.argtypes = [HANDLE, wt.LPCWSTR, wt.BOOL]
    dbgx.SymFromAddrW.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(SYMBOL_INFOW)]
    dbgx.SymGetLineFromAddrW64.argtypes = [HANDLE, ULONG64, ctypes.POINTER(ULONG64), ctypes.POINTER(IMAGEHLP_LINEW64)]
    exe = os.path.abspath(args[0])
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + "_%03d" % int((time.time() % 1) * 1000)
    report = os.path.join(out_dir, "capture_%s.txt" % stamp)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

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
        open(report, "w", encoding="utf-8").write("\n".join(lines))
        return 2
    hProcess = pi.hProcess
    modules = {}            # base -> (path, size)
    threads = {}            # tid -> (handle, created-at, start address)
    order = []              # thread creation order
    first_chance = {}
    exit_code = None
    captured = False
    say("started pid %d  (waiting; the program window is yours to use)" % pi.dwProcessId)

    ev = DEBUG_EVENT()
    while True:
        if not k32.WaitForDebugEvent(ctypes.byref(ev), 0xFFFFFFFF):
            say("WaitForDebugEvent failed, error %d" % ctypes.get_last_error())
            break
        code, tid = ev.dwDebugEventCode, ev.dwThreadId
        status = DBG_CONTINUE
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
                if first_chance[exc] <= 3:
                    say("  first-chance exception 0x%08X (%s) at 0x%X, thread %d  -> left to the program"
                        % (exc, STATUS_NAMES.get(exc, "?"), rec.ExceptionAddress or 0, tid))
                status = DBG_EXCEPTION_NOT_HANDLED        # the program's own SEH/C++/VEH handlers must run
            else:
                if captured:
                    # the same event came back (non-continuable exceptions such as fast-fail are re-delivered
                    # until the debugger swallows them): end the process with the exception's own code
                    say("    (event re-delivered by the system -> process ended by the capture tool with the same code)")
                    k32.TerminateProcess(hProcess, exc)
                    exit_code = exc
                    k32.ContinueDebugEvent(ev.dwProcessId, tid, DBG_CONTINUE)
                    break
                captured = True
                say("")
                say("*** UNHANDLED exception 0x%08X (%s)  thread %d  at %.3f s after start"
                    % (exc, STATUS_NAMES.get(exc, "?"), tid, time.time() - t0))
                info = list(rec.ExceptionInformation)[:rec.NumberParameters]
                if exc == 0xC0000005 and len(info) >= 2:
                    say("    %s address 0x%016X" % ("write to" if info[0] == 1 else "read from" if info[0] == 0 else "execute at", info[1]))
                elif exc == 0xC0000409 and info:
                    say("    fast-fail code %d" % info[0])
                elif exc == 0xE06D7363:
                    for s in describe_cxx_exception(hProcess, info, modules):
                        say(s)
                ctx = ctypes.create_string_buffer(1232 + 16)
                caddr = (ctypes.addressof(ctx) + 15) & ~15
                ctypes.c_uint32.from_address(caddr + 0x30).value = 0x10000B   # CONTEXT_AMD64 | CONTROL | INTEGER
                hThread = threads.get(tid, (None,))[0]
                rip = rsp = None
                if hThread:
                    k32.GetThreadContext(hThread, caddr)
                    rsp = ctypes.c_uint64.from_address(caddr + 0x98).value
                    rip = ctypes.c_uint64.from_address(caddr + 0xF8).value
                # dump with the exception (the program's own filter does not run under a debugger)
                dump = os.path.join(out_dir, "crash_%s.dmp" % stamp)
                hf = k32.CreateFileW(dump, 0x40000000, 0, None, 2, 0x80, None)
                # ExceptionParam is NOT passed: with it, dbghelp 10.0.19041 and 10.0.22551 both crash internally
                # (access violation reading -1) whoever owns the pointers -- tested in and out of the target.
                # The dump still holds every thread's context and stack; the exception itself is in this report.
                dok = False
                for dtype in (opts["dump-type"], 0x0000):
                    try:
                        dok = dbgx.MiniDumpWriteDump(hProcess, pi.dwProcessId, hf, dtype, None, None, None)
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
                # symbols: the process is still alive and suspended -> resolve against its loaded modules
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

                say("    faulting instruction: 0x%016X  %s" % (rip or 0, resolve(rip) if rip else "?"))
                if hThread and rsp:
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
                    say("    candidate return addresses on the faulting thread's stack (top = most recent; stale values possible; %d KB read):" % (got // 1024))
                    for i in range(0, got - 7, 8):
                        v = struct.unpack_from("<Q", buf, i)[0]
                        if module_of(v, modules):
                            say("      rsp+0x%04x  0x%016X  %s" % (i, v, resolve(v - 1)))
                            shown += 1
                            if shown >= 40:
                                break
                    if not shown:
                        say("      (no code addresses found on the stack)")
                status = DBG_EXCEPTION_NOT_HANDLED             # let it die exactly as it would have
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
            k32.ContinueDebugEvent(ev.dwProcessId, tid, DBG_CONTINUE)
            break
        k32.ContinueDebugEvent(ev.dwProcessId, tid, status)

    say("")
    say("process ended %.1f s after start, exit code 0x%08X (%d)" % (time.time() - t0, exit_code or 0, exit_code or 0))
    if exit_code is not None and not captured:
        say("  %s" % ({3: "abort() -- typical of std::terminate (uncaught C++ exception, a joinable std::thread destroyed, a noexcept function that threw)",
                      0: "ExitProcess(0) / normal return from main", 0x40010004: "killed from outside (task manager / another process)"}.get(
                          exit_code, STATUS_NAMES.get(exit_code, "no exception was reported to the debugger before the exit"))))
    if first_chance:
        say("first-chance exceptions seen (handled by the program itself): " + ", ".join("0x%08X x%d" % kv for kv in sorted(first_chance.items())))
    say("threads created: %d; the last 10 (id, created after start, start address's module):" % len(order))
    for t, at, sa in order[-10:]:
        m = module_of(sa or 0, modules)
        say("    tid %-6d %8.3f s  start 0x%016X  %s" % (t, at, sa or 0, os.path.basename(m[1]) if m else "?"))
    if pi.hProcess:
        k32.CloseHandle(pi.hProcess)
    if pi.hThread:
        k32.CloseHandle(pi.hThread)
    open(report, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("")
    print("report: %s" % report)
    return 0


def subprocess_cmdline(args):
    return " ".join('"%s"' % a.replace('"', '\\"') if (" " in a or not a) else a for a in args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
