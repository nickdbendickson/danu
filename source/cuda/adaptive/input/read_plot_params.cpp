// Danu (GPL-3.0), 2026-12-16: the results-folder mkdir goes through danu_make_dir()
// in danu_shell.h instead of sprintf()+system() on an unquoted dirroot, which let a
// plot-params file inject shell commands.
#include "read_plot_params.h"
#include "../../../danu_shell.h"

PlottingParams read_plot_params
(
	const char* input_filename
)
{
	PlottingParams plot_params = PlottingParams();

	plot_params.vtk           = read_keyword_bool(input_filename, "vtk", 3);
	plot_params.c_prop        = read_keyword_bool(input_filename, "c_prop", 6);
	plot_params.raster_out    = read_keyword_bool(input_filename, "raster_out", 10);
	plot_params.voutput_stage = read_keyword_bool(input_filename, "voutput_stage", 13);
	plot_params.cumulative    = read_keyword_bool(input_filename, "cumulative", 10);
	
	read_keyword_str(input_filename, "resroot", 7, plot_params.resroot);
	read_keyword_str(input_filename, "dirroot", 7, plot_params.dirroot);

	// if no result filename prefix is specified
	if (plot_params.resroot[0] == '\0')
	{
		// default prefix is "res"
		sprintf(plot_params.resroot, "%s", "res");
	}
    
    // if no results folder name is specified
	if (plot_params.dirroot[0] == '\0')
	{
		// results folder name is "res"
		sprintf(plot_params.dirroot, "%s", "res");
	}

	danu_make_dir(plot_params.dirroot);

	return plot_params;
}