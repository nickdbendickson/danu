// Danu (GPL-3.0), 2026-12-16: unit test for the pure danu_scan_token core in
// source/danu_token.h. Compiled with DANU_TOKEN_PURE_ONLY so only the status-returning
// core is exercised (the abort wrappers call exit() and are not under test here). Each
// case writes a small stream with tmpfile(), rewinds, and checks the token, its length
// and the status, including that an overlong token reports OVERFLOW (reject-and-report)
// rather than truncating silently, and that the trailing delimiter is consumed so the
// next read continues correctly. Exits non-zero on the first failed assertion.
#define DANU_TOKEN_PURE_ONLY
#include "../../source/danu_token.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>

static int failures = 0;

static void check(bool ok, const char *msg)
{
	if (!ok) { fprintf(stderr, "FAIL: %s\n", msg); failures++; }
}

// Write `content` to a fresh temp stream positioned at the start.
static FILE *stream_of(const char *content)
{
	FILE *fp = tmpfile();
	if (!fp) { fprintf(stderr, "tmpfile() failed\n"); exit(2); }
	fputs(content, fp);
	rewind(fp);
	return fp;
}

int main(void)
{
	char buf[8];
	size_t len;
	int r;

	// 1. A single token, no surrounding whitespace.
	{
		FILE *fp = stream_of("hello");
		r = danu_scan_token(fp, buf, sizeof(buf), &len);
		check(r == DANU_TOKEN_OK && len == 5 && strcmp(buf, "hello") == 0, "single token");
		fclose(fp);
	}

	// 2. Leading whitespace (spaces, tab, newline) is skipped.
	{
		FILE *fp = stream_of("  \t\n hi");
		r = danu_scan_token(fp, buf, sizeof(buf), &len);
		check(r == DANU_TOKEN_OK && len == 2 && strcmp(buf, "hi") == 0, "leading whitespace skipped");
		fclose(fp);
	}

	// 3. Two tokens read in sequence; the delimiter between them is consumed.
	{
		FILE *fp = stream_of("aa bb");
		r = danu_scan_token(fp, buf, sizeof(buf), &len);
		check(r == DANU_TOKEN_OK && strcmp(buf, "aa") == 0, "first of two tokens");
		r = danu_scan_token(fp, buf, sizeof(buf), &len);
		check(r == DANU_TOKEN_OK && strcmp(buf, "bb") == 0, "second of two tokens");
		fclose(fp);
	}

	// 4. A token of exactly cap-1 characters fits (no false overflow).
	{
		char small[4];              // holds 3 chars + NUL
		FILE *fp = stream_of("abc stop");
		r = danu_scan_token(fp, small, sizeof(small), &len);
		check(r == DANU_TOKEN_OK && len == 3 && strcmp(small, "abc") == 0, "exact-fit token");
		fclose(fp);
	}

	// 5. A token of cap characters overflows: OVERFLOW, dst holds the cap-1 prefix.
	{
		char small[4];              // holds 3 chars + NUL
		FILE *fp = stream_of("abcd");
		r = danu_scan_token(fp, small, sizeof(small), &len);
		check(r == DANU_TOKEN_OVERFLOW && len == 3 && strcmp(small, "abc") == 0, "overlong token reports OVERFLOW");
		fclose(fp);
	}

	// 6. A header-style "key value": read the key, then read the number that follows.
	{
		FILE *fp = stream_of("ncols 123");
		r = danu_scan_token(fp, buf, sizeof(buf), &len);
		check(r == DANU_TOKEN_OK && strcmp(buf, "ncols") == 0, "header key token");
		int v = 0;
		int got = fscanf(fp, "%d", &v);
		check(got == 1 && v == 123, "number after token still reads");
		fclose(fp);
	}

	// 7. Empty stream reports EOF with an empty, terminated buffer.
	{
		FILE *fp = stream_of("");
		buf[0] = 'x';
		r = danu_scan_token(fp, buf, sizeof(buf), &len);
		check(r == DANU_TOKEN_EOF && len == 0 && buf[0] == '\0', "empty stream -> EOF");
		fclose(fp);
	}

	// 8. Whitespace-only stream also reports EOF.
	{
		FILE *fp = stream_of("   \n\t ");
		r = danu_scan_token(fp, buf, sizeof(buf), &len);
		check(r == DANU_TOKEN_EOF && len == 0, "whitespace-only stream -> EOF");
		fclose(fp);
	}

	if (failures == 0) { printf("danu_token unit test: all cases passed\n"); return 0; }
	fprintf(stderr, "danu_token unit test: %d failure(s)\n", failures);
	return 1;
}
