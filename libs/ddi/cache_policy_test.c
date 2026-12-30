/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Host test of the disk cache decisions of amdgpu_wddm_vkd3d.dll (ddi_cache_policy.h) and of libvkd3d's file calls on
 * a path outside every ANSI code page (vkd3d_file_utils.h). No GPU, no device. The files go to a directory under the
 * current directory, which the test removes. Prints PASSED or FAILED and returns 0 or 1.
 */

#include "ddi_cache_policy.h"
#include "vkd3d_file_utils.h"

#include <aclapi.h>
#include <fcntl.h>
#include <io.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

static unsigned int failures;

#define CHECK(x) do { if (!(x)) { ++failures; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

static void test_group_keys(void)
{
    static const wchar_t game[] = L"vkd3d-proton.witcher3.exe.cache";
    const size_t key = wcslen(game);

    CHECK(bc250_cache_group_key_length(game) == key);
    CHECK(bc250_cache_group_key_length(L"vkd3d-proton.witcher3.exe.cache.write") == key);
    CHECK(bc250_cache_group_key_length(L"vkd3d-proton.witcher3.exe.cache.merge") == key);
    CHECK(bc250_cache_group_key_length(L"vkd3d-proton.witcher3.exe.cache.driver") == key);
    CHECK(bc250_cache_group_key_length(L"vkd3d-proton.witcher3.exe.cache.pso-log.txt") == key);
    CHECK(bc250_cache_group_key_length(L"vkd3d-proton.witcher3.exe.cache.driver.4242.7.tmp") == key);
    /* A program whose name has ".cache" in it keeps its whole name in the key. */
    CHECK(bc250_cache_group_key_length(L"vkd3d-proton.a.cache.exe.cache.write") ==
            wcslen(L"vkd3d-proton.a.cache.exe.cache"));
    CHECK(bc250_cache_group_key_length(L"vkd3d-proton.a.cache.exe.cache.driver.1.2.tmp") ==
            wcslen(L"vkd3d-proton.a.cache.exe.cache"));
    /* Not the engine's. */
    CHECK(!bc250_cache_group_key_length(L"vkd3d-proton.cache"));
    CHECK(!bc250_cache_group_key_length(L"vkd3d-proton.game.exe.cache.old"));
    CHECK(!bc250_cache_group_key_length(L"vkd3d-proton.game.exe.tmp"));
    CHECK(!bc250_cache_group_key_length(L"dxvk.game.exe.cache"));
    CHECK(!bc250_cache_group_key_length(L"notes.txt"));
    CHECK(!bc250_cache_group_key_length(NULL));
}

static void test_trim(void)
{
    struct bc250_cache_group g[4];

    /* Within the budget: nothing goes. */
    memset(g, 0, sizeof(g));
    g[0].size = 300; g[0].last_write = 1;
    g[1].size = 300; g[1].last_write = 2;
    CHECK(bc250_cache_plan_trim(g, 2, 600) == 600);
    CHECK(!g[0].drop && !g[1].drop);

    /* The oldest goes first, the current one is kept while others can go. */
    memset(g, 0, sizeof(g));
    g[0].size = 500; g[0].last_write = 10;
    g[1].size = 500; g[1].last_write = 5;
    g[2].size = 500; g[2].last_write = 1; g[2].current = true;
    g[3].size = 500; g[3].last_write = 7;
    CHECK(bc250_cache_plan_trim(g, 4, 1000) == 1000);
    CHECK(g[1].drop && g[3].drop && !g[0].drop && !g[2].drop);

    /* The current one alone over the budget: it starts over. */
    memset(g, 0, sizeof(g));
    g[0].size = 2000; g[0].current = true;
    g[1].size = 10; g[1].last_write = 3;
    CHECK(bc250_cache_plan_trim(g, 2, 1000) == 0);
    CHECK(g[0].drop && g[1].drop);

    /* No groups. */
    CHECK(bc250_cache_plan_trim(g, 0, 1000) == 0);
}

static bool sid_rule(BYTE authority, DWORD count, DWORD first)
{
    SID_IDENTIFIER_AUTHORITY a = { { 0, 0, 0, 0, 0, authority } };
    PSID sid = NULL;
    bool result;

    if (!AllocateAndInitializeSid(&a, (BYTE)count, first, 1001, 1002, 1003, 0, 0, 0, 0, &sid))
        return false;
    result = bc250_sid_has_driver_cache((const SID *)sid);
    FreeSid(sid);
    return result;
}

static void test_accounts(void)
{
    CHECK(sid_rule(5, 4, SECURITY_NT_NON_UNIQUE));   /* S-1-5-21-...: a local or domain user */
    CHECK(sid_rule(12, 4, 1));                       /* S-1-12-1-...: a Microsoft Entra ID user */
    CHECK(!sid_rule(5, 1, SECURITY_LOCAL_SYSTEM_RID));   /* S-1-5-18 */
    CHECK(!sid_rule(5, 1, SECURITY_LOCAL_SERVICE_RID));  /* S-1-5-19 */
    CHECK(!sid_rule(5, 2, 90));                      /* S-1-5-90-...: Window Manager\DWM-n */
    CHECK(!sid_rule(5, 2, 96));                      /* S-1-5-96-...: Font Driver Host\UMFD-n */
    CHECK(!sid_rule(5, 2, SECURITY_SERVICE_ID_BASE_RID));   /* S-1-5-80-...: a service */
    CHECK(!bc250_sid_has_driver_cache(NULL));

    CHECK(bc250_option_is_true(L"1") && bc250_option_is_true(L"TRUE") && bc250_option_is_true(L"Yes") &&
            bc250_option_is_true(L"y"));
    CHECK(!bc250_option_is_true(L"0") && !bc250_option_is_true(L"false") && !bc250_option_is_true(L"") &&
            !bc250_option_is_true(L"2") && !bc250_option_is_true(NULL));
}

/* libvkd3d's cache file calls on a directory named with characters that no ANSI code page holds together. */
static void test_files(void)
{
    WCHAR base[MAX_PATH], dir[MAX_PATH];
    char udir[MAX_PATH * 3], a[MAX_PATH * 3], b[MAX_PATH * 3];
    struct vkd3d_memory_mapped_file mapped;
    FILE *file;

    if (!GetCurrentDirectoryW(ARRAYSIZE(base), base) ||
            swprintf(dir, ARRAYSIZE(dir), L"%ls\\cache-\x0141ucja-\x65e5\x672c-\x0416", base) < 0)
    {
        CHECK(!"no test directory");
        return;
    }
    RemoveDirectoryW(dir);
    CHECK(CreateDirectoryW(dir, NULL) || GetLastError() == ERROR_ALREADY_EXISTS);
    CHECK(WideCharToMultiByte(CP_UTF8, 0, dir, -1, udir, sizeof(udir), NULL, NULL) > 0);
    snprintf(a, sizeof(a), "%s\\vkd3d-proton.test.exe.cache.write", udir);
    snprintf(b, sizeof(b), "%s\\vkd3d-proton.test.exe.cache", udir);

    CHECK((file = vkd3d_file_open_exclusive_write(a)) != NULL);
    if (file)
    {
        CHECK(fwrite("archive", 1, 7, file) == 7);
        fclose(file);
    }
    /* Exclusive: a second writer is refused. */
    CHECK((file = vkd3d_file_open_exclusive_write(a)) == NULL);
    if (file)
        fclose(file);
    CHECK(vkd3d_file_rename_no_replace(a, b));
    /* A target that exists is refused, and the source stays. */
    CHECK((file = vkd3d_file_open(a, "wb")) != NULL);
    if (file)
        fclose(file);
    CHECK(!vkd3d_file_rename_no_replace(a, b));
    CHECK(vkd3d_file_delete(a));
    memset(&mapped, 0, sizeof(mapped));
    CHECK(vkd3d_file_map_read_only(b, &mapped) && mapped.mapped_size == 7 && !memcmp(mapped.mapped, "archive", 7));
    /* The read archive goes while it is mapped (FILE_SHARE_DELETE), as a cache CLEAR needs. */
    CHECK(vkd3d_file_delete(b));
    vkd3d_file_unmap(&mapped);

    CHECK((file = vkd3d_file_open(a, "wb")) != NULL);
    if (file)
    {
        CHECK(fwrite("driver", 1, 6, file) == 6);
        fclose(file);
    }
    CHECK((file = vkd3d_file_open(b, "wb")) != NULL);
    if (file)
        fclose(file);
    CHECK(vkd3d_file_rename_overwrite(a, b));
    CHECK((file = vkd3d_file_open(b, "rb")) != NULL);
    if (file)
    {
        char text[8] = {0};
        CHECK(fread(text, 1, sizeof(text), file) == 6 && !memcmp(text, "driver", 6));
        fclose(file);
    }
    CHECK(vkd3d_file_delete(b));
    CHECK(!vkd3d_file_delete(b));

    /* Test 1: overwrite succeeds under a Modify-only restricted token without WRITE_DAC. */
    {
        WCHAR sub_dir[MAX_PATH];
        char usub[MAX_PATH * 3], ra[MAX_PATH * 3], rb[MAX_PATH * 3];
        SID_IDENTIFIER_AUTHORITY world_auth = SECURITY_WORLD_SID_AUTHORITY;
        PSID world_sid = NULL;
        PACL old_dacl = NULL, new_dacl = NULL;
        PSECURITY_DESCRIPTOR sd = NULL;
        HANDLE token = NULL, restricted = NULL, imp = NULL;
        bool impersonating = false;

        CHECK(swprintf(sub_dir, ARRAYSIZE(sub_dir), L"%ls\\m-only", dir) > 0);
        RemoveDirectoryW(sub_dir);
        CHECK(CreateDirectoryW(sub_dir, NULL) || GetLastError() == ERROR_ALREADY_EXISTS);
        CHECK(WideCharToMultiByte(CP_UTF8, 0, sub_dir, -1, usub, sizeof(usub), NULL, NULL) > 0);
        snprintf(ra, sizeof(ra), "%s\\vkd3d-proton.test.exe.cache.write", usub);
        snprintf(rb, sizeof(rb), "%s\\vkd3d-proton.test.exe.cache", usub);

        if (AllocateAndInitializeSid(&world_auth, 1, SECURITY_WORLD_RID, 0, 0, 0, 0, 0, 0, 0, &world_sid))
        {
            if (GetNamedSecurityInfoW(sub_dir, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
                    NULL, NULL, &old_dacl, NULL, &sd) == ERROR_SUCCESS)
            {
                EXPLICIT_ACCESSW ea;
                DWORD acl_err;

                memset(&ea, 0, sizeof(ea));
                ea.grfAccessPermissions = FILE_GENERIC_READ | FILE_GENERIC_WRITE | FILE_GENERIC_EXECUTE | DELETE;
                ea.grfAccessMode = GRANT_ACCESS;
                ea.grfInheritance = OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE;
                ea.Trustee.TrusteeForm = TRUSTEE_IS_SID;
                ea.Trustee.TrusteeType = TRUSTEE_IS_WELL_KNOWN_GROUP;
                ea.Trustee.ptstrName = (LPWCH)world_sid;
                if (SetEntriesInAclW(1, &ea, old_dacl, &new_dacl) == ERROR_SUCCESS)
                {
                    acl_err = SetNamedSecurityInfoW(sub_dir, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
                            NULL, NULL, new_dacl, NULL);
                    CHECK(acl_err == ERROR_SUCCESS || acl_err == ERROR_ACCESS_DENIED);
                    if (acl_err == ERROR_SUCCESS &&
                            OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_QUERY, &token))
                    {
                        SID_AND_ATTRIBUTES restrict_sid;

                        restrict_sid.Sid = world_sid;
                        restrict_sid.Attributes = 0;
                        if (CreateRestrictedToken(token, DISABLE_MAX_PRIVILEGE, 0, NULL, 0, NULL,
                                1, &restrict_sid, &restricted) &&
                                DuplicateToken(restricted, SecurityImpersonation, &imp))
                        {
                            impersonating = ImpersonateLoggedOnUser(imp) != 0;
                            CHECK(impersonating);
                        }
                    }
                }
            }
        }

        CHECK((file = vkd3d_file_open(ra, "wb")) != NULL);
        if (file)
        {
            CHECK(fwrite("newtok", 1, 6, file) == 6);
            fclose(file);
        }
        CHECK((file = vkd3d_file_open(rb, "wb")) != NULL);
        if (file)
        {
            CHECK(fwrite("oldtok", 1, 6, file) == 6);
            fclose(file);
        }

        CHECK(vkd3d_file_rename_overwrite(ra, rb));
        if (impersonating)
            RevertToSelf();
        if (imp)
            CloseHandle(imp);
        if (restricted)
            CloseHandle(restricted);
        if (token)
            CloseHandle(token);
        if (new_dacl)
            LocalFree(new_dacl);
        if (sd)
            LocalFree(sd);
        if (world_sid)
            FreeSid(world_sid);

        CHECK((file = vkd3d_file_open(rb, "rb")) != NULL);
        if (file)
        {
            char text[8] = {0};
            CHECK(fread(text, 1, sizeof(text), file) == 6 && !memcmp(text, "newtok", 6));
            fclose(file);
        }
        CHECK(!vkd3d_file_delete(ra));
        CHECK(vkd3d_file_delete(rb));
        CHECK(RemoveDirectoryW(sub_dir));
    }

    /* Test 2: overwrite succeeds while a concurrent reader holds the target with FILE_SHARE_READ | FILE_SHARE_DELETE. */
    {
        WCHAR *wide_b = vkd3d_file_wide_path(b);
        HANDLE reader = INVALID_HANDLE_VALUE;

        CHECK((file = vkd3d_file_open(a, "wb")) != NULL);
        if (file)
        {
            CHECK(fwrite("fresh1", 1, 6, file) == 6);
            fclose(file);
        }
        CHECK((file = vkd3d_file_open(b, "wb")) != NULL);
        if (file)
        {
            CHECK(fwrite("stale1", 1, 6, file) == 6);
            fclose(file);
        }
        if (wide_b)
            reader = CreateFileW(wide_b, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        CHECK(reader != INVALID_HANDLE_VALUE);
        CHECK(vkd3d_file_rename_overwrite(a, b));
        if (reader != INVALID_HANDLE_VALUE)
            CloseHandle(reader);
        CHECK((file = vkd3d_file_open(b, "rb")) != NULL);
        if (file)
        {
            char text[8] = {0};
            CHECK(fread(text, 1, sizeof(text), file) == 6 && !memcmp(text, "fresh1", 6));
            fclose(file);
        }
        CHECK(!vkd3d_file_delete(a));
        CHECK(vkd3d_file_delete(b));
        free(wide_b);
    }

    /* Test 3: failed overwrite leaves target intact and logs the Windows error code. */
    {
        char log_path[MAX_PATH * 3];
        WCHAR *wide_b = vkd3d_file_wide_path(b);
        WCHAR *wide_log;
        HANDLE reader = INVALID_HANDLE_VALUE;
        int saved_stderr = -1, log_fd = -1;

        snprintf(log_path, sizeof(log_path), "%s\\vkd3d-proton.test.err.log", udir);
        wide_log = vkd3d_file_wide_path(log_path);
        CHECK((file = vkd3d_file_open(a, "wb")) != NULL);
        if (file)
        {
            CHECK(fwrite("newbad", 1, 6, file) == 6);
            fclose(file);
        }
        CHECK((file = vkd3d_file_open(b, "wb")) != NULL);
        if (file)
        {
            CHECK(fwrite("intact", 1, 6, file) == 6);
            fclose(file);
        }
        if (wide_b)
            reader = CreateFileW(wide_b, GENERIC_READ, FILE_SHARE_READ, NULL,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        CHECK(reader != INVALID_HANDLE_VALUE);

        SetEnvironmentVariableA("VKD3D_DEBUG", "err");
        SetEnvironmentVariableA("VKD3D_LOG_FILE", NULL);
        SetEnvironmentVariableA("AMDGPU_WDDM_GAMELOG", NULL);
        if (wide_log)
        {
            fflush(stderr);
            saved_stderr = _dup(2);
            log_fd = _wopen(wide_log, _O_BINARY | _O_WRONLY | _O_CREAT | _O_TRUNC, _S_IREAD | _S_IWRITE);
            if (saved_stderr >= 0 && log_fd >= 0)
                _dup2(log_fd, 2);
        }
        CHECK(!vkd3d_file_rename_overwrite(a, b));
        fflush(stderr);
        if (saved_stderr >= 0)
        {
            _dup2(saved_stderr, 2);
            _close(saved_stderr);
        }
        if (log_fd >= 0)
            _close(log_fd);
        if (reader != INVALID_HANDLE_VALUE)
            CloseHandle(reader);

        CHECK((file = vkd3d_file_open(b, "rb")) != NULL);
        if (file)
        {
            char text[8] = {0};
            CHECK(fread(text, 1, sizeof(text), file) == 6 && !memcmp(text, "intact", 6));
            fclose(file);
        }
        CHECK((file = vkd3d_file_open(log_path, "rb")) != NULL);
        if (file)
        {
            char log_buf[512] = {0};
            size_t n = fread(log_buf, 1, sizeof(log_buf) - 1, file);
            fclose(file);
            log_buf[n] = '\0';
            CHECK(strstr(log_buf, "error 32") != NULL);
        }
        CHECK(vkd3d_file_delete(log_path));
        CHECK(vkd3d_file_delete(a));
        CHECK(vkd3d_file_delete(b));
        free(wide_log);
        free(wide_b);
    }

    CHECK(RemoveDirectoryW(dir));
}

int main(void)
{
    test_group_keys();
    test_trim();
    test_accounts();
    test_files();
    printf(failures ? "FAILED: %u checks\n" : "PASSED\n", failures);
    return failures ? 1 : 0;
}
