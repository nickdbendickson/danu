#include "read_keyword_bool.h"
// Danu (GPL-3.0), 2026-12-15: sscanf %s into keyword_buf[128] was unbounded; a token >127 chars
// overflowed. Bounded to %127s.

bool read_keyword_bool
(
	const char* filename,
	const char* keyword,
	const int&  num_char
)
{
	if (num_char > 128)
	{
		fprintf(stderr, "Keyword length %s exceeds keyword buffer size 128, file: %s line: %d.\n", keyword, __FILE__, __LINE__);
		exit(-1);
	}

	FILE* fp = fopen(filename, "r");

	if (NULL == fp)
	{
		fprintf(stderr, "Error opening file %s for reading keyword %s, file: %s line: %d.\n", filename, keyword, __FILE__, __LINE__);
		exit(-1);
	}

	char keyword_buf[128] = {'\0'};
	char line_buf   [255] = {'\0'};

	while ( strncmp(keyword_buf, keyword, num_char) )
	{
		if ( NULL == fgets(line_buf, sizeof(line_buf), fp) )
		{
			fprintf(stderr, "Keyword %s not found when reading file %s.\n", keyword, filename);
			fclose(fp);
			return false;
		}

		sscanf(line_buf, "%127s", keyword_buf);
	}

	fclose(fp);

	return true;
}