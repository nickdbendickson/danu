// Unit test for danu_opencl_order() in source/opencl/opencl_select.h (issue #49).
//
// Locks in how the OpenCL back ends choose a device: DANU_OPENCL_DEVICE names
// exactly one device and nothing else is tried, a value that names no device
// (out of range, not all digits, empty) is refused instead of being replaced by
// the default, and without it the devices are tried in a fixed order, GPUs
// first, so a first GPU that Danu refuses is followed by the next device rather
// than ending the OpenCL path. The function is pure, so no OpenCL driver or
// header is needed here.
#include "../../source/opencl/opencl_select.h"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;

static std::string show(const std::vector<int> &v)
{
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

static std::vector<int> ints(std::initializer_list<int> l) { return std::vector<int>(l); }

// want may be NULL; devices is a string of G (GPU) and c (other) per device
static void expect_order(const char *want, const char *devices, std::vector<int> expect)
{
    std::vector<bool> is_gpu;
    for (const char *s = devices; *s; s++) is_gpu.push_back(*s == 'G');
    std::vector<int> order;
    std::string why;
    bool ok = danu_opencl_order(want, is_gpu, order, why);
    if (!ok || order != expect)
    {
        fprintf(stderr, "FAIL [want=%s devices=%s]: ok=%d order=%s why=\"%s\" want order %s\n",
                want ? want : "(unset)", devices, (int)ok, show(order).c_str(), why.c_str(), show(expect).c_str());
        fails++;
    }
}

// want must be refused: nothing to try, and why names the variable
static void expect_refused(const char *want, const char *devices)
{
    std::vector<bool> is_gpu;
    for (const char *s = devices; *s; s++) is_gpu.push_back(*s == 'G');
    std::vector<int> order;
    std::string why;
    bool ok = danu_opencl_order(want, is_gpu, order, why);
    bool named = why.find("DANU_OPENCL_DEVICE") != std::string::npos || !want;
    if (ok || !order.empty() || why.empty() || !named)
    {
        fprintf(stderr, "FAIL [want=%s devices=%s]: expected refusal, got ok=%d order=%s why=\"%s\"\n",
                want ? want : "(unset)", devices, (int)ok, show(order).c_str(), why.c_str());
        fails++;
    }
}

int main(void)
{
    // no DANU_OPENCL_DEVICE: a fixed order, GPUs first then the rest, each as enumerated
    expect_order(NULL, "G",    ints({0}));
    expect_order(NULL, "c",    ints({0}));
    expect_order(NULL, "cG",   ints({1, 0}));     // the GPU before the CPU device of platform 0
    expect_order(NULL, "GcGc", ints({0, 2, 1, 3}));
    expect_order(NULL, "ccc",  ints({0, 1, 2}));
    // the same input always gives the same order (no dependence on anything else)
    for (int k = 0; k < 3; k++) expect_order(NULL, "cGGc", ints({1, 2, 0, 3}));

    // DANU_OPENCL_DEVICE=n: that device and only that one, GPU or not, first or not
    expect_order("0",  "GG",  ints({0}));
    expect_order("1",  "GG",  ints({1}));
    expect_order("0",  "cG",  ints({0}));         // a CPU device, named: tried, the GPU is not
    expect_order("3",  "GcGc", ints({3}));
    expect_order("01", "GG",  ints({1}));         // leading zero: still an index

    // a value that names no device is refused, never swapped for the default
    expect_refused("2",     "GG");                // out of range
    expect_refused("999",   "GcGc");
    expect_refused("0",     "");                  // no device at all
    expect_refused("99999999999999999999", "GG"); // too long for a long
    expect_refused("-1",    "GG");
    expect_refused("+1",    "GG");
    expect_refused("1 ",    "GG");
    expect_refused("0abc",  "GG");
    expect_refused("abc",   "GG");
    expect_refused("",      "GG");

    // no DANU_OPENCL_DEVICE and no device: nothing to try
    expect_refused(NULL, "");

    if (fails)
    {
        fprintf(stderr, "%d assertion(s) failed\n", fails);
        return 1;
    }
    printf("opencl_select: all assertions passed\n");
    return 0;
}
