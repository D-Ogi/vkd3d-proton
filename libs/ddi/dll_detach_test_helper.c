/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdlib.h>

static HANDLE g_worker_ready;
static HANDLE g_worker_stop;
static HANDLE g_worker_done;
static int *g_freelibrary_sentinel;

static DWORD WINAPI worker_thread_proc(LPVOID param)
{
    (void)param;
    if (g_worker_ready)
        SetEvent(g_worker_ready);
    /* Wait for an explicit stop signal (only reachable while process is alive,
     * e.g. on FreeLibrary; ExitProcess terminates this thread before DllMain
     * runs DLL_PROCESS_DETACH, so g_worker_done will never be signaled). */
    if (g_worker_stop)
        WaitForSingleObject(g_worker_stop, INFINITE);
    if (g_worker_done)
        SetEvent(g_worker_done);
    return 0;
}

static void __cdecl deadlock_atexit_handler(void)
{
    /* Models CRT atexit / static destructor tearing down a worker thread or
     * waiting on a synchronization object owned by a thread already killed by
     * ExitProcess: blocks forever under the loader lock on process exit. */
    if (g_worker_stop)
        SetEvent(g_worker_stop);
    if (g_worker_done)
        WaitForSingleObject(g_worker_done, INFINITE);
}

static void __cdecl freelibrary_sentinel_handler(void)
{
    if (g_freelibrary_sentinel)
        *g_freelibrary_sentinel = 1;
}

__declspec(dllexport) int __cdecl vkd3d_detach_helper_arm_deadlock(void)
{
    HANDLE thread;

    g_worker_ready = CreateEventA(NULL, TRUE, FALSE, NULL);
    g_worker_stop = CreateEventA(NULL, TRUE, FALSE, NULL);
    g_worker_done = CreateEventA(NULL, TRUE, FALSE, NULL);
    if (!g_worker_ready || !g_worker_stop || !g_worker_done)
        return 0;
    thread = CreateThread(NULL, 0, worker_thread_proc, NULL, 0, NULL);
    if (!thread)
        return 0;
    if (WaitForSingleObject(g_worker_ready, 5000) != WAIT_OBJECT_0)
        return 0;
    CloseHandle(thread);
    return atexit(deadlock_atexit_handler) == 0 ? 1 : 0;
}

__declspec(dllexport) int __cdecl vkd3d_detach_helper_arm_sentinel(int *sentinel)
{
    if (!sentinel)
        return 0;
    g_freelibrary_sentinel = sentinel;
    *g_freelibrary_sentinel = 0;
    return atexit(freelibrary_sentinel_handler) == 0 ? 1 : 0;
}
