/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

BOOL WINAPI _DllMainCRTStartup(HINSTANCE instance, DWORD reason, LPVOID reserved);

/* Skip CRT process-termination teardown (atexit / static destructors) when the
 * OS is tearing down the process: other threads may already have been killed
 * while holding internal locks, which would deadlock under the loader lock.
 * Dynamic FreeLibrary (reserved == NULL) and attach/thread notifications run
 * the normal CRT entry point unchanged. */
__declspec(safebuffers) BOOL WINAPI vkd3d_wddm2_dll_entry(
        HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    if (reason == DLL_PROCESS_DETACH && reserved != NULL)
        return TRUE;
    return _DllMainCRTStartup(instance, reason, reserved);
}
