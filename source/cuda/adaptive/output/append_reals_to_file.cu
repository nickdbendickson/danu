// Danu (GPL-3.0), 2026-12-16: csv path built with snprintf into fullpath[800] (was a
// 255-byte buffer, sprintf or a silently truncating snprintf).
#include "append_reals_to_file.cuh"
// Danu (GPL-3.0), 2026-12-15: .csv path now built with snprintf instead of
// unbounded sprintf (fullpath[255] already fit the short literal names).

__host__
void append_reals_to_file
(
	const char* filename,
	const char* dirroot,
	real*       d_results,
	const int&  array_length,
	const bool  first_t_step
)
{
	// allocating host array to copy_cuda device array to 
	real* h_results = new real[array_length];

	size_t bytes = array_length * sizeof(real);

	copy_cuda
	(
		h_results,
		d_results,
		bytes
	);

	FILE* fp;

	char fullpath[800] = {'\0'};

	snprintf(fullpath, sizeof(fullpath), "%s%s%s", dirroot, filename, ".csv");

	fp = (first_t_step) ? fopen(fullpath, "w") : fopen(fullpath, "a");

	if (NULL == fp)
	{
		fprintf(stderr, "Error opening file : %s", filename);
		exit(-1);
	}

	for (int i = 0; i < array_length; i++)
	{
		fprintf(fp, "%" NUM_FIG NUM_FRMT ",", h_results[i]);
	}
	
	fprintf(fp, "\n");

	fclose(fp);

	delete[] h_results;
}