#include "read_test_case.h"
// Danu (GPL-3.0), 2026-12-15: sscanf %s into buf[64] was unbounded; a first token >63 chars overflowed.
// Bounded to %63s and initialised buf (it was read by strncmp while uninit).

int read_test_case(const char* input_file)
{
	FILE* fp = fopen(input_file, "r");

	if (NULL == fp)
	{
		fprintf(stderr, "Error opening input file for test case, file: %s, line: %d.\n", __FILE__, __LINE__);
		exit(-1);
	}

	char str[255];
	char buf[64] = {'\0'};
	int  test_case = 0;

	while ( strncmp(buf, "test_case", 9) )
	{
		if (NULL == fgets(str, sizeof(str), fp))
		{
			printf("No test case number found, assuming realistic test case with number 0.\n");
			fclose(fp);
			return 0;
		}

		int num_read = sscanf(str, "%63s %d", buf, &test_case);
	}

	fclose(fp);
	
	printf("Test case: %d\n", test_case);

	const int max_test_case = 23;

	if (test_case > max_test_case || test_case < 0)
	{
		printf("Error: please rerun and enter a number between 0 and %d for the test case number. Exiting program, file: %s, line: %d.\n", max_test_case, __FILE__, __LINE__);
		exit(-1);
	}

	return test_case;
}
