// Danu (GPL-3.0), 2026-12-16: shared helpers for running shell commands safely,
// factored out of the danu_gzip_file() copies that had been duplicated (and had
// drifted) in source/output.cpp and source/cuda/io.templates.cpp. Keeping the
// quoting in one place lets it be unit-tested (tests/unit/test_shell_quote.cpp) and
// reused by every output path, so a long or hostile results/output name read from a
// .par (or plot-params) file can no longer overflow a fixed command buffer or inject
// a shell command through system().
#ifndef DANU_SHELL_H
#define DANU_SHELL_H

#include <string>

// Build the command that gzips `filename` into `cmd`, quoting the name so a path
// with spaces or shell metacharacters reaches gzip verbatim and cannot inject a
// command through system().
//
// POSIX: the name is wrapped in single quotes and an embedded single quote is
// emitted as the usual '\'' sequence; every name is accepted.
//
// Windows (cmd.exe): the name is wrapped in double quotes. Inside a double-quoted
// cmd.exe string only '%' (variable expansion, which cannot be reliably quoted for
// system()) and '"' (which closes the quoted region, letting the rest of the name
// run as a command) can break out. A '"' is illegal in a Windows path so refusing it
// costs nothing; a '%' is legal in a name but must still be refused because it
// expands. For such a name this returns false and leaves `cmd` holding only the
// "gzip -9 -f " prefix; the caller should skip gzipping (the file stays written, just
// uncompressed) rather than gzip the wrong target or allow an injection.
//
// Returns true when `cmd` holds a command that is safe to run, false when the name
// was refused. Depends only on <string> so the unit test can exercise both branches.
inline bool danu_build_gzip_command(const char *filename, std::string &cmd)
{
	cmd = "gzip -9 -f ";
#ifdef _WIN32
	for (const char *c = filename; *c; c++)
		if (*c == '%' || *c == '"')
			return false;
	cmd += '"';
	cmd += filename;
	cmd += '"';
#else
	cmd += '\'';
	for (const char *c = filename; *c; c++)
	{
		if (*c == '\'')
			cmd += "'\\''";
		else
			cmd += *c;
	}
	cmd += '\'';
#endif
	return true;
}

#ifndef DANU_SHELL_QUOTE_ONLY
// The rest needs libc/system headers. The unit test defines DANU_SHELL_QUOTE_ONLY so
// it can compile danu_build_gzip_command() for both platform branches on one host
// (the Windows branch needs no Windows headers), without pulling in <direct.h>.
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif

// gzip a file whose name may be long or hold spaces and shell characters, building
// the command with danu_build_gzip_command() so the name is always quoted (or safely
// refused). Replaces the fixed-buffer sprintf()+system() gzip calls scattered across
// the output paths.
inline void danu_gzip_file(const char *filename)
{
	std::string cmd;
	if (!danu_build_gzip_command(filename, cmd))
	{
		fprintf(stderr, "Warning: not gzipping %s (name contains '%%' or a double quote)\n", filename);
		return;
	}
	if (system(cmd.c_str()) != 0)
		fprintf(stderr, "Warning: %s failed\n", cmd.c_str());
}

// Create directory `path` directly, without a shell. The old "mkdir <path>" system()
// commands interpolated an unquoted path from the .par / plot-params file, so a path
// with shell metacharacters ran arbitrary commands. Returns 0 on success (as
// mkdir()/_mkdir() do); the caller may ignore the result, matching the old behaviour.
inline int danu_make_dir(const char *path)
{
#ifdef _WIN32
	return _mkdir(path);
#else
	return mkdir(path, 0777);
#endif
}
#endif // DANU_SHELL_QUOTE_ONLY

#endif // DANU_SHELL_H
