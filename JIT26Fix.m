// JIT26Fix: lets the iSH runtime JIT inside Minis run on TXM devices (A15+ on iOS 26+).
//
// Minis 1.17 build 1 maps its 120 MB code region the pre-TXM way (RW original, RX remap) and therefore
// refuses the debugger route on iOS 26 (setting runtimeJITAllowDebuggerOnNewOS, off). On TXM the RX side
// must be the original entry and be prepared by the debugger before its RW alias exists. This dylib:
//   1. registers runtimeJITAllowDebuggerOnNewOS = YES (volatile, not persisted),
//   2. rebinds mmap / vm_remap / mprotect in the main executable's GOT,
//   3. when iSH asks for its 120 MB RW region while a debugger is attached (P_TRACED), builds the region in
//      the TXM order with the StikDebug universal protocol (brk #0xf00d: x16=1 prepare, x16=0 detach),
//      probes it, and hands iSH the RW view; iSH's vm_remap/mprotect for that region return the RX view.
// Anything else (no debugger, older iOS, prepare refused, probe failed) leaves iSH on AOJIT, never a crash
// on purpose: a failed prepare returns MAP_FAILED and iSH logs "permitted, but mapping the code region failed".
// The same flow SwiptermKit uses (VMM/cpu/cpu_jit_memory.c).
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <errno.h>
#include <libkern/OSCacheControl.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <mach/mach.h>
#include <setjmp.h>
#include <signal.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

#define REGION_SIZE (120u << 20)   // iSH asbestos/guest-arm64/jit.c REGION_SIZE
#define PAGE16 (16u << 10)
#define BRK_F00D 0xD43E01A0u

static vm_address_t g_rx, g_rw;
static size_t g_size;

#define LOG(fmt, ...) NSLog(@"[JIT26Fix] " fmt, ##__VA_ARGS__)

// ---------------------------------------------------------------- debugger protocol (StikDebug universal.js)

__attribute__((naked, noinline)) static void *jit26_prepare(void *address, size_t length) {
    __asm__("mov x16, #1\n"
            "brk #0xf00d\n"
            "ret\n");
}

__attribute__((naked, noinline)) static void jit26_detach(void) {
    __asm__("mov x16, #0\n"
            "brk #0xf00d\n"
            "ret\n");
}

// Safety net: a brk #0xf00d nobody handles would kill the process. Skip it and return 0.
static void trap_handler(int sig, siginfo_t *info, void *ctx) {
    (void)info;
    arm_thread_state64_t *st = &((ucontext_t *)ctx)->uc_mcontext->__ss;
    uintptr_t pc = (uintptr_t)arm_thread_state64_get_pc(*st);
    if (*(const uint32_t *)pc != BRK_F00D) {
        struct sigaction dfl = {.sa_handler = SIG_DFL};
        sigaction(sig, &dfl, NULL);
        return;
    }
    st->__x[0] = 0;
    arm_thread_state64_set_pc_fptr(*st, (void *)(pc + 4));
}

static bool traced(void) {
    int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()};
    struct kinfo_proc kp;
    size_t sz = sizeof(kp);
    memset(&kp, 0, sz);
    return sysctl(mib, 4, &kp, &sz, NULL, 0) == 0 && (kp.kp_proc.p_flag & P_TRACED) != 0;
}

// ---------------------------------------------------------------- probe

static sigjmp_buf probe_jmp;
static void probe_handler(int sig) { siglongjmp(probe_jmp, sig); }

static bool probe_page(uint8_t *rx, uint8_t *rw) {
    const uint32_t stub[2] = {0x52800000u | (0x5A17u << 5), 0xD65F03C0u};   // mov w0,#0x5a17 ; ret
    memcpy(rw, stub, sizeof(stub));
    sys_icache_invalidate(rx, sizeof(stub));
    int sig = sigsetjmp(probe_jmp, 1);
    if (sig) {
        LOG(@"probe at %p trapped with signal %d", rx, sig);
        return false;
    }
    uint32_t (*fn)(void) = (uint32_t (*)(void))(void *)rx;
    uint32_t v = fn();
    if (v != 0x5A17) {
        LOG(@"probe at %p returned 0x%x", rx, v);
        return false;
    }
    return true;
}

static bool probe(uint8_t *rx, uint8_t *rw, size_t size) {
    static const int sigs[] = {SIGBUS, SIGSEGV, SIGILL, SIGTRAP};
    struct sigaction saved[4], act = {.sa_handler = probe_handler, .sa_flags = SA_NODEFER};
    for (int i = 0; i < 4; i++) sigaction(sigs[i], &act, &saved[i]);
    size_t last = size - PAGE16;
    bool ok = probe_page(rx, rw) && probe_page(rx + last, rw + last);
    for (int i = 0; i < 4; i++) sigaction(sigs[i], &saved[i], NULL);
    return ok;
}

// ---------------------------------------------------------------- region in TXM order

static void *make_region(size_t size) {
    mach_port_t task = mach_task_self();
    vm_address_t rx = 0, rw = 0;
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    if (vm_allocate(task, &rx, size, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) {
        LOG(@"vm_allocate failed");
        return NULL;
    }
    if (mprotect((void *)rx, size, PROT_READ | PROT_EXEC) != 0) {
        LOG(@"mprotect RX failed: %s", strerror(errno));
        vm_deallocate(task, rx, size);
        return NULL;
    }
    struct sigaction saved, act = {.sa_sigaction = trap_handler, .sa_flags = SA_SIGINFO};
    sigaction(SIGTRAP, &act, &saved);
    void *got = jit26_prepare((void *)rx, size);
    jit26_detach();
    sigaction(SIGTRAP, &saved, NULL);
    if (got != (void *)rx) {
        LOG(@"debugger did not prepare the region (got %p, wanted %p): is the JIT enabler using universal.js?",
            got, (void *)rx);
        vm_deallocate(task, rx, size);
        return NULL;
    }
    vm_prot_t cur, max;
    kern_return_t kr = vm_remap(task, &rw, size, 0, VM_FLAGS_ANYWHERE, task, rx, FALSE, &cur, &max, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS || mprotect((void *)rw, size, PROT_READ | PROT_WRITE) != 0) {
        LOG(@"RW alias failed: kr=0x%x errno=%s", kr, strerror(errno));
        if (rw) vm_deallocate(task, rw, size);
        vm_deallocate(task, rx, size);
        return NULL;
    }
    (void)mlock((void *)rw, size);
    if (!probe((uint8_t *)rx, (uint8_t *)rw, size)) {
        munlock((void *)rw, size);
        vm_deallocate(task, rw, size);
        vm_deallocate(task, rx, size);
        return NULL;
    }
    g_rx = rx;
    g_rw = rw;
    g_size = size;
    LOG(@"region ready: RX %p RW %p %zu MB in %.1fs", (void *)rx, (void *)rw, size >> 20,
        CFAbsoluteTimeGetCurrent() - t0);
    return (void *)rw;
}

// ---------------------------------------------------------------- hooks (main executable GOT only)

static void *hook_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    if (addr == NULL && len == REGION_SIZE && prot == (PROT_READ | PROT_WRITE) && (flags & MAP_ANON) && fd == -1) {
        static int handed;
        if (g_rx && !handed) {
            handed = 1;
            LOG(@"handing the prepared region to iSH (RW %p, RX %p)", (void *)g_rw, (void *)g_rx);
            return (void *)g_rw;
        }
        // CS_DEBUGGED is set but no region was prepared at launch: iSH's own dual mapping would be killed by
        // TXM on first execution, so refuse and let it run on AOJIT.
        LOG(@"code region requested but none was prepared at launch: staying on AOJIT "
            @"(launch Minis from StikDebug with universal.js)");
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return mmap(addr, len, prot, flags, fd, off);
}

static kern_return_t hook_vm_remap(vm_map_t target_task, vm_address_t *target, vm_size_t size, vm_address_t mask,
                                   int flags, vm_map_t src_task, vm_address_t src, boolean_t copy, vm_prot_t *cur,
                                   vm_prot_t *max, vm_inherit_t inherit) {
    if (g_rx && src == g_rw && size == g_size) {
        *target = g_rx;
        if (cur) *cur = VM_PROT_READ | VM_PROT_EXECUTE;
        if (max) *max = VM_PROT_READ | VM_PROT_EXECUTE;
        return KERN_SUCCESS;
    }
    return vm_remap(target_task, target, size, mask, flags, src_task, src, copy, cur, max, inherit);
}

static int hook_mprotect(void *addr, size_t len, int prot) {
    if (g_rx && (vm_address_t)addr == g_rx && len == g_size)
        return 0;   // already RX and prepared; do not touch it
    return mprotect(addr, len, prot);
}

struct hook { const char *name; void *fn; int done; };
static struct hook hooks[] = {
    {"_mmap", (void *)hook_mmap, 0},
    {"_vm_remap", (void *)hook_vm_remap, 0},
    {"_mprotect", (void *)hook_mprotect, 0},
};

static void rebind_image(const struct mach_header_64 *mh, intptr_t slide) {
    const struct segment_command_64 *linkedit = NULL;
    const struct symtab_command *symtab = NULL;
    const struct dysymtab_command *dysymtab = NULL;
    const uint8_t *p = (const uint8_t *)(mh + 1);
    for (uint32_t i = 0; i < mh->ncmds; i++) {
        const struct load_command *lc = (const struct load_command *)p;
        if (lc->cmd == LC_SEGMENT_64 && !strcmp(((const struct segment_command_64 *)lc)->segname, SEG_LINKEDIT))
            linkedit = (const struct segment_command_64 *)lc;
        else if (lc->cmd == LC_SYMTAB)
            symtab = (const struct symtab_command *)lc;
        else if (lc->cmd == LC_DYSYMTAB)
            dysymtab = (const struct dysymtab_command *)lc;
        p += lc->cmdsize;
    }
    if (!linkedit || !symtab || !dysymtab || !dysymtab->nindirectsyms) {
        LOG(@"main executable has no symbol tables; hooks not installed");
        return;
    }
    uintptr_t base = (uintptr_t)slide + linkedit->vmaddr - linkedit->fileoff;
    const struct nlist_64 *syms = (const struct nlist_64 *)(base + symtab->symoff);
    const char *strs = (const char *)(base + symtab->stroff);
    const uint32_t *ind = (const uint32_t *)(base + dysymtab->indirectsymoff);

    p = (const uint8_t *)(mh + 1);
    for (uint32_t i = 0; i < mh->ncmds; i++) {
        const struct load_command *lc = (const struct load_command *)p;
        p += lc->cmdsize;
        if (lc->cmd != LC_SEGMENT_64) continue;
        const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
        if (strncmp(seg->segname, "__DATA", 6) && strncmp(seg->segname, "__AUTH", 6)) continue;
        const struct section_64 *sect = (const struct section_64 *)(seg + 1);
        for (uint32_t s = 0; s < seg->nsects; s++, sect++) {
            uint32_t type = sect->flags & SECTION_TYPE;
            if (type != S_NON_LAZY_SYMBOL_POINTERS && type != S_LAZY_SYMBOL_POINTERS) continue;
            void **slots = (void **)((uintptr_t)slide + sect->addr);
            const uint32_t *idx = ind + sect->reserved1;
            for (uint64_t k = 0; k < sect->size / sizeof(void *); k++) {
                uint32_t si = idx[k];
                if (si & (INDIRECT_SYMBOL_ABS | INDIRECT_SYMBOL_LOCAL)) continue;
                const char *name = strs + syms[si].n_un.n_strx;
                for (size_t h = 0; h < sizeof(hooks) / sizeof(hooks[0]); h++) {
                    if (strcmp(name, hooks[h].name)) continue;
                    vm_address_t page = (vm_address_t)&slots[k] & ~(vm_address_t)(vm_page_size - 1);
                    kern_return_t kr = vm_protect(mach_task_self(), page, vm_page_size, FALSE,
                                                  VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY);
                    if (kr != KERN_SUCCESS) {
                        LOG(@"vm_protect for %s failed 0x%x", name, kr);
                        continue;
                    }
                    slots[k] = hooks[h].fn;
                    if (!strncmp(seg->segname, "__DATA_CONST", 12) || !strncmp(seg->segname, "__AUTH_CONST", 12))
                        vm_protect(mach_task_self(), page, vm_page_size, FALSE, VM_PROT_READ);
                    hooks[h].done++;
                }
            }
        }
    }
}


// Launched through DVT processcontrol (iosdev / StikDebug), stdout and stderr are a pipe to the
// launcher, which goes away after the JIT handshake. NSLog also writes to stderr, so once that pipe
// fills, the next log call blocks the calling thread forever (seen: main thread in writev ->
// scene-update watchdog 0x8BADF00D). Point them at /dev/null; os_log is unaffected.
static void detach_stdio(void) {
    int fd = open("/dev/null", O_WRONLY);
    if (fd < 0) return;
    for (int i = 1; i <= 2; i++) {
        struct stat st;
        if (fstat(i, &st) == 0 && (S_ISFIFO(st.st_mode) || S_ISSOCK(st.st_mode))) dup2(fd, i);
    }
    close(fd);
}

__attribute__((constructor)) static void jit26fix_init(void) {
    detach_stdio();
    if (@available(iOS 26.0, *)) {
    } else {
        return;   // the app already allows the debugger route before iOS 26
    }
    for (uint32_t i = 0; i < _dyld_image_count(); i++) {
        const struct mach_header_64 *mh = (const struct mach_header_64 *)_dyld_get_image_header(i);
        if (mh->filetype != MH_EXECUTE) continue;
        rebind_image(mh, _dyld_get_image_vmaddr_slide(i));
        break;
    }
    if (!hooks[0].done || !hooks[1].done || !hooks[2].done) {
        LOG(@"hooks incomplete (mmap %d, vm_remap %d, mprotect %d): leaving the app unchanged",
            hooks[0].done, hooks[1].done, hooks[2].done);
        return;
    }
    [[NSUserDefaults standardUserDefaults] registerDefaults:@{@"runtimeJITAllowDebuggerOnNewOS" : @YES}];
    // Prepare now, while the JIT enabler is still attached and before the app's Go runtime starts its signal
    // storm (every signal stops a traced process). iSH maps its region much later, when the shell first runs.
    if (traced()) {
        LOG(@"armed, debugger attached: preparing the %u MB code region now", REGION_SIZE >> 20);
        if (make_region(REGION_SIZE)) {
            setenv("ISH_JIT_HOT", "16", 1);
            LOG(@"hot threshold = 16");
        } else
            LOG(@"prepare failed: iSH stays on AOJIT this launch");
    } else {
        LOG(@"armed, no debugger attached: runtime JIT stays off (AOJIT as usual)");
    }
}
