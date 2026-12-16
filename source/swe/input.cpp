// Danu (GPL-3.0), 2026-12-16: the ascii-raster / DG2 slope-file header keys are read
// with danu_read_token (source/danu_token.h), which aborts on an overlong token
// instead of letting a field width truncate it and leave the tail in the stream,
// desyncing the following NODATA and grid-data reads.
// Danu (GPL-3.0), 2026-12-16: ascii-raster / DG2 slope-file headers are read with
// %799s (destination is dummy[800]) so a long header token cannot overflow the stack
// buffer (was unbounded fscanf %s).
#include "input.h"
#include "../danu_token.h"

void read_ascfile
(
	const char* filename,
	Pars *Parptr,
	NUMERIC_TYPE *field,
	const char* message,
	const int verbose
)
{
	FILE *fp;
	char dummy[800];
	NUMERIC_TYPE no_data_value = -9999;

	fp = fopen_or_die(filename, "r", message, verbose);
	for (int i=0; i<5; i++)
	{
		danu_read_token(fp, dummy, sizeof(dummy), "ascii raster header key");
		danu_read_token(fp, dummy, sizeof(dummy), "ascii raster header value");
	}
	danu_read_token(fp, dummy, sizeof(dummy), "ascii raster header (NODATA_value)");
	fscanf(fp, "%" NUM_FMT"", &no_data_value);
	for (int j=0; j<Parptr->ysz; j++)
	{
		for (int i=0; i<Parptr->xsz; i++)
		{
			fscanf(fp, "%" NUM_FMT"", field + j*Parptr->xsz + i);
			if (FABS(field[i + j*Parptr->xsz] - no_data_value) < C(1e-12))
			{
				field[j*Parptr->xsz + i] = C(0.0);
			}
		}
	}
	fclose(fp);
}
