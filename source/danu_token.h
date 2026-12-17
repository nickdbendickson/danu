// Danu (GPL-3.0), 2026-12-16: shared helper for reading whitespace-delimited tokens
// from untrusted input files with reject-and-report on overflow. The CPU input
// parsers read raster-header keys and boundary/time-series names into fixed stack or
// name buffers using scanf field widths. A field width keeps the read in bounds, but
// it stops at the limit and leaves the rest of an overlong token in the stream --
// shifting the following numeric reads (a desynced raster header) -- or it silently
// truncates a name, so the name no longer matches the full name in the .bdy file and
// the boundary/point-source time series is left null for the solver to dereference.
// danu_read_token reads exactly what the field width would for a well-formed token,
// but aborts with the project's usual "ERROR ... Aborting" message when a token would
// exceed its buffer, instead of truncating and continuing. The pure danu_scan_token
// core (status return, no exit) is unit-tested in tests/unit/test_token.cpp.
#ifndef DANU_TOKEN_H
#define DANU_TOKEN_H

#include <cstddef>
#include <cstdio>

// Status codes returned by danu_scan_token.
#define DANU_TOKEN_OK        0   // a token was read and NUL-terminated in dst
#define DANU_TOKEN_OVERFLOW  1   // token is longer than cap-1 (dst holds the prefix)
#define DANU_TOKEN_EOF     (-1)  // end of file / error reached before any token

// Whitespace exactly as scanf's %s skips and stops on (the C-locale isspace set).
inline int danu_token_is_space(int c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

// Read one whitespace-delimited token from fp into dst (capacity cap, including the
// terminating NUL), skipping any leading whitespace, exactly as "%<cap-1>s" would for
// a well-formed token. The trailing delimiter is consumed. On return dst is always
// NUL-terminated (dst[0] == '\0' when no token was available), and *len_out, when not
// null, receives the token length. Returns DANU_TOKEN_OK, DANU_TOKEN_OVERFLOW (the
// token reached cap non-whitespace characters, so a field width would have truncated
// it), or DANU_TOKEN_EOF. Pure: never calls exit(), so it can be unit-tested.
inline int danu_scan_token(FILE *fp, char *dst, size_t cap, size_t *len_out)
{
	size_t n = 0;
	int c;

	if (len_out) *len_out = 0;
	if (cap == 0) return DANU_TOKEN_OVERFLOW;
	dst[0] = '\0';

	do { c = fgetc(fp); } while (c != EOF && danu_token_is_space(c));
	if (c == EOF) return DANU_TOKEN_EOF;

	while (c != EOF && !danu_token_is_space(c))
	{
		if (n >= cap - 1)
		{
			dst[n] = '\0';
			if (len_out) *len_out = n;
			return DANU_TOKEN_OVERFLOW;
		}
		dst[n++] = (char)c;
		c = fgetc(fp);
	}

	dst[n] = '\0';
	if (len_out) *len_out = n;
	return DANU_TOKEN_OK;
}

#ifndef DANU_TOKEN_PURE_ONLY

#include <cstdlib>
#include <cstring>
#include <climits>

// Report a fatal input-parse error in the project's usual form (compare fopen_or_die):
// write to both stderr and stdout, then exit. `what` names the field being read.
inline void danu_token_abort(const char *what)
{
	fprintf(stderr, "ERROR: %s: token longer than its buffer. Aborting.\n", what);
	printf("ERROR: %s: token longer than its buffer. Aborting.\n", what);
	exit(-1);
}

// Report a fatal input-parse error for a field whose value is missing or invalid
// (a non-numeric or negative count/dimension), in the same form as fopen_or_die.
inline void danu_input_abort(const char *what)
{
	fprintf(stderr, "ERROR: %s. Aborting.\n", what);
	printf("ERROR: %s. Aborting.\n", what);
	exit(-1);
}

// Reject an element count / grid-cell product read from (or derived from) untrusted
// input that the engine cannot address. Allocation sizes and cell indices are computed
// in int throughout ((xsz+1)*(ysz+1), xsz*ysz*zsz, npoints*80, i + j*xsz + k*xsz*ysz),
// so a value past INT_MAX wraps to a small or negative int: the buffer is under-allocated
// while the fill loops still run over the full dimensions -- a heap overflow. Callers pass
// the product already widened to long long; this aborts before any allocation when it
// (or a negative intermediate) would not fit in a signed 32-bit int.
inline void danu_check_count(long long count, const char *what)
{
	if (count < 0 || count > INT_MAX) danu_input_abort(what);
}

// Read one whitespace-delimited token into dst[cap], aborting (reject-and-report) if
// the token would overflow the buffer. End of file leaves dst empty and is NOT fatal
// here -- the callers' own counts and loops decide that -- so, relative to a bare
// "%<cap-1>s", only an overlong token changes behaviour. Returns the token length.
inline size_t danu_read_token(FILE *fp, char *dst, size_t cap, const char *what)
{
	size_t n = 0;
	int r = danu_scan_token(fp, dst, cap, &n);
	if (r == DANU_TOKEN_OVERFLOW) danu_token_abort(what);
	return n;
}

// Copy a NUL-terminated name into a fixed slot of cap bytes (including the NUL),
// aborting (reject-and-report) if it would not fit, instead of silently truncating a
// name that must later match in full. On success dst holds a copy of src.
inline void danu_copy_name_or_die(char *dst, size_t cap, const char *src, const char *what)
{
	size_t len = strlen(src);
	if (cap == 0 || len >= cap) danu_token_abort(what);
	memcpy(dst, src, len);
	dst[len] = '\0';
}

#endif // DANU_TOKEN_PURE_ONLY

#endif // DANU_TOKEN_H
