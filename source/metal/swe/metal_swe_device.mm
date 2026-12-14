// Danu (GPL-3.0), 2026-12-08: the Metal device for the shallow-water kernels
// (FV2, DG2; gpu/swe/swe_device.h) on Apple Silicon. Every buffer is shared storage, so
// the host reads and writes the GPU's memory directly once the queued work is
// done. Kernels are encoded into one serial compute encoder (each dispatch
// sees the writes of the one before) until the host needs the memory.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../../gpu/swe/swe_device.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace danu {
namespace swe {
namespace {

// A failed GPU command leaves the buffers half updated: stop rather than go on.
void danu_metal_wait(id<MTLCommandBuffer> cb)
{
	[cb waitUntilCompleted];
	if (cb.status == MTLCommandBufferStatusError)
	{
		printf("\nDanu: a Metal command failed (%s); results are not reliable\n",
			cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown error");
		exit(1);
	}
}

class MetalDevice : public Device
{
	int verbose;
	bool ok;
	id<MTLDevice> device;
	id<MTLCommandQueue> queue;
	id<MTLComputePipelineState> pso[2];
	int cur;
	id<MTLCommandBuffer> cb;
	id<MTLComputeCommandEncoder> enc;
	id<MTLBuffer> buf[B_COUNT];
	std::string devname;

	static id<MTLLibrary> load_library(id<MTLDevice> dev, int verbose)
	{
		NSString *name = @"metal_swe_kernels.metallib";
		NSMutableArray *paths = [NSMutableArray array];
		NSString *b = [[NSBundle mainBundle] pathForResource:@"metal_swe_kernels" ofType:@"metallib"];
		if (b) [paths addObject:b];
		NSString *exe = [[NSProcessInfo processInfo] arguments][0];
		[paths addObject:[[exe stringByDeletingLastPathComponent] stringByAppendingPathComponent:name]];
		[paths addObject:name];
		for (NSString *p in paths)
		{
			if (![[NSFileManager defaultManager] fileExistsAtPath:p]) continue;
			NSError *err = nil;
			id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
			if (lib) { if (verbose) printf("Danu Metal: kernels %s\n", [p UTF8String]); return lib; }
		}
		printf("Danu Metal: metal_swe_kernels.metallib not found beside the executable\n");
		return nil;
	}

	void flush()
	{
		if (enc) { [enc endEncoding]; enc = nil; }
		if (cb)
		{
			[cb commit];
			danu_metal_wait(cb);
			if (cb.status == MTLCommandBufferStatusError)
			{
				printf("Danu Metal: GPU error: %s\n", [[cb.error localizedDescription] UTF8String]);
				exit(1);
			}
			cb = nil;
		}
	}

public:
	MetalDevice(int v) : verbose(v), ok(true), cur(-1), cb(nil), enc(nil)
	{
		for (int s = 0; s < B_COUNT; s++) buf[s] = nil;
		if (sizeof(NUMERIC_TYPE) != 4)
		{
			printf("Danu Metal: only the single-precision build runs on Metal\n");
			ok = false; return;
		}
		device = MTLCreateSystemDefaultDevice();
		if (!device) { ok = false; return; }
		queue = [device newCommandQueue];
		id<MTLLibrary> lib = load_library(device, verbose);
		if (!lib) { ok = false; return; }
		const char *names[2] = {"dsw_fv2", "dsw_dg2"};
		for (int q = 0; q < 2; q++)
		{
			id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:names[q]]];
			NSError *err = nil;
			pso[q] = f ? [device newComputePipelineStateWithFunction:f error:&err] : nil;
			if (!pso[q])
			{
				printf("Danu Metal: %s: %s\n", names[q], err ? [[err localizedDescription] UTF8String] : "missing");
				ok = false; return;
			}
		}
		devname = std::string("Metal ") + [[device name] UTF8String];
	}

	~MetalDevice() { flush(); }

	bool usable() const { return ok; }
	const char *name() const { return devname.c_str(); }

	bool alloc(int slot, size_t n)
	{
		flush();
		id<MTLBuffer> b = [device newBufferWithLength:(n > 0 ? n : 16) options:MTLResourceStorageModeShared];
		if (!b) return false;
		memset([b contents], 0, [b length]);
		buf[slot] = b;
		return true;
	}

	void *ptr(int slot) { return [buf[slot] contents]; }

	void run(const DswParams &P, int gx, int gy, int u, int a, int b, int out)
	{
		if (!cb) cb = [queue commandBuffer];
		if (!enc)
		{
			enc = [cb computeCommandEncoder];
			cur = -1;
			for (int s = 0; s < B_COUNT; s++)
				if (!(s >= B_U1 && s <= B_OUTDUMMY)) [enc setBuffer:buf[s] offset:0 atIndex:s];
		}
		int want = P.scheme == DSW_SCHEME_DG2 ? 1 : 0;
		if (want != cur) { [enc setComputePipelineState:pso[want]]; cur = want; }
		id<MTLComputePipelineState> ps = pso[want];
		[enc setBuffer:buf[u] offset:0 atIndex:B_U1];
		[enc setBuffer:buf[a] offset:0 atIndex:B_UX];
		[enc setBuffer:buf[b] offset:0 atIndex:B_UINT];
		[enc setBuffer:buf[out] offset:0 atIndex:B_OUTDUMMY];
		[enc setBytes:&P length:sizeof(DswParams) atIndex:B_COUNT];
		NSUInteger w = ps.threadExecutionWidth;
		NSUInteger h = gy > 1 ? MAX((NSUInteger)1, ps.maxTotalThreadsPerThreadgroup / w) : 1;
		if (h > 8) h = 8;
		[enc dispatchThreads:MTLSizeMake(gx, gy > 1 ? gy : 1, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
	}

	void host_begin() { flush(); }
	void host_end() {}
	void read(int slot, void *dst, size_t n) { flush(); memcpy(dst, [buf[slot] contents], n); }
	void write(int slot, const void *src, size_t n) { flush(); memcpy([buf[slot] contents], src, n); }
};

} // namespace

Device *make_metal_device(int verbose)
{
	MetalDevice *d = new MetalDevice(verbose);
	if (!d->usable()) { delete d; return NULL; }
	return d;
}

} // namespace swe
} // namespace danu

// lisflood -devices: the Metal devices and whether Danu can use them
void danu_metal_print_info()
{
	@autoreleasepool
	{
		NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
		if ([all count] == 0)
		{
			printf("Metal: compiled in, but no Metal device (a virtual machine without a GPU?)\n\n");
			return;
		}
		for (NSUInteger k = 0; k < [all count]; k++)
		{
			id<MTLDevice> d = all[k];
			printf("Metal device %d: %s\n", (int)k, [[d name] UTF8String]);
			printf("  memory shared with the host  %s\n", d.hasUnifiedMemory ? "yes" : "no");
			printf("  low power                    %s\n", d.isLowPower ? "yes" : "no");
			printf("  largest buffer               %.1f GB\n", (double)[d maxBufferLength] / 1073741824.0);
			printf("  Danu can run on it           %s\n", d.hasUnifiedMemory
				? "yes (FV1, FV2, DG2, ACC; single-precision build only)"
				: "NO: Danu's Metal back ends need memory shared with the CPU (Apple Silicon)");
			printf("\n");
		}
	}
}
