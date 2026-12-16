// Unit test for danu_build_gzip_command() in source/danu_shell.h.
//
// Locks in the shell-quoting / injection-refusal behaviour that the gzip output
// path depends on: a results or output file name that contains spaces or shell
// metacharacters must reach gzip verbatim (POSIX) or be refused (Windows), never
// run as a command. DANU_SHELL_QUOTE_ONLY keeps this to the pure, header-only
// quoting function so both platform branches compile on a single host.
#define DANU_SHELL_QUOTE_ONLY
#include "../../source/danu_shell.h"

#include <cstdio>
#include <string>

static int fails = 0;

static void expect_cmd(const char *name, const char *want)
{
    std::string cmd;
    bool ok = danu_build_gzip_command(name, cmd);
    if (!ok || cmd != want)
    {
        fprintf(stderr, "FAIL [%s]: ok=%d cmd=\"%s\" want=\"%s\"\n",
                name, (int)ok, cmd.c_str(), want);
        fails++;
    }
}

#ifdef _WIN32
static void expect_refused(const char *name)
{
    std::string cmd;
    bool ok = danu_build_gzip_command(name, cmd);
    if (ok)
    {
        fprintf(stderr, "FAIL [%s]: expected refusal, got cmd=\"%s\"\n", name, cmd.c_str());
        fails++;
    }
}
#endif

int main(void)
{
#ifdef _WIN32
    expect_cmd("out.asc",     "gzip -9 -f \"out.asc\"");
    expect_cmd("my file.asc", "gzip -9 -f \"my file.asc\"");
    expect_cmd("a&b|c.asc",   "gzip -9 -f \"a&b|c.asc\""); // & | are inert inside cmd.exe quotes
    expect_refused("a%PATH%.asc");  // % expands even inside quotes -> refuse
    expect_refused("a\".asc");      // a double quote closes the quoted region -> refuse
#else
    expect_cmd("out.asc",        "gzip -9 -f 'out.asc'");
    expect_cmd("my file.asc",    "gzip -9 -f 'my file.asc'");
    expect_cmd("a'b.asc",        "gzip -9 -f 'a'\\''b.asc'");    // embedded single quote escaped
    expect_cmd("x; rm -rf ~",    "gzip -9 -f 'x; rm -rf ~'");     // ; and ~ inert inside single quotes
    expect_cmd("$(touch pwned)", "gzip -9 -f '$(touch pwned)'");  // command substitution inert
    expect_cmd("`id`",           "gzip -9 -f '`id`'");            // backticks inert
    expect_cmd("a%b\"c.asc",     "gzip -9 -f 'a%b\"c.asc'");      // % and " are ordinary on POSIX
#endif
    if (fails)
    {
        fprintf(stderr, "%d assertion(s) failed\n", fails);
        return 1;
    }
    printf("danu_shell: all shell-quote assertions passed\n");
    return 0;
}
