// Danu (GPL-3.0), 2026-12-08: the Metal back end for the dense loops of the
// CPU ACC solver (see gpu/acc_backend.h).
//
// Apple Silicon shares memory between CPU and GPU. At start-up the arrays the
// kernels touch are moved into shared Metal buffers and the Arrays pointers
// are pointed at them, so the stock CPU routines that IterateQ still runs
// (boundaries, point sources, DryCheck, rain, output) work on the very memory
// the GPU uses, with no copies. Every call waits for the GPU before returning.
// finish() copies the arrays back into their original allocations and
// restores the pointers, so LF's clean-up frees what it allocated.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../../gpu/acc_backend.h"
#include <vector>
#include <cstring>
#include <algorithm>

namespace {

// A failed GPU command leaves the arrays half updated: stop rather than go on.
static void danu_metal_wait(id<MTLCommandBuffer> cb)
{
	[cb waitUntilCompleted];
	if (cb.status == MTLCommandBufferStatusError)
	{
		printf("\nDanu: a Metal command failed (%s); results are not reliable\n",
			cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown error");
		exit(1);
	}
}

struct MaximaArgs { float t, Tstep, DepthThresh, nullval; int n; };

static const uint32_t kSegLen = 256;

class MetalAccBackend : public DanuAccBackend
{
	Pars *Par;
	Arrays *Arr;
	id<MTLDevice> device;
	id<MTLCommandQueue> queue;
	id<MTLComputePipelineState> psMax, psFx, psFy, psH, psQs, psMaxima, psDry;
	id<MTLBuffer> bParams, bParamsQ, bSeg, bDummy, bCount, bList;
	bool max_ready;          // bSeg holds the max depth of the current H
	bool pending;            // a deferred depth update waits for end_step
	std::vector<int> cand;
	std::vector<float> segHost;
	uint32_t nseg;
	bool ok;

	struct Moved { void **field; void *orig; size_t bytes; id<MTLBuffer> buf; };
	std::vector<Moved> moved;
	id<MTLBuffer> bDEM, bH, bQx, bQy, bQxold, bQyold, bN, bMask, bVx, bVy, bMaxVx, bMaxVy,
		bInit, bTotal, bMaxH, bMaxHtm;

	id<MTLBuffer> move(void **field, size_t bytes)
	{
		if (*field == NULL) return bDummy;
		id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		if (!b) { ok = false; return bDummy; }
		memcpy([b contents], *field, bytes);
		moved.push_back({field, *field, bytes, b});
		*field = [b contents];
		return b;
	}

	id<MTLComputePipelineState> pipe(id<MTLLibrary> lib, const char *fn, int verbose)
	{
		NSError *err = nil;
		id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
		if (!f) { if (verbose) printf("Metal ACC: kernel %s missing\n", fn); ok = false; return nil; }
		id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:&err];
		if (!p) { if (verbose) printf("Metal ACC: %s: %s\n", fn, [[err localizedDescription] UTF8String]); ok = false; }
		return p;
	}

	static id<MTLLibrary> load_library(id<MTLDevice> dev, int verbose)
	{
		NSString *name = @"metal_acc_kernels.metallib";
		NSMutableArray *paths = [NSMutableArray array];
		NSString *b = [[NSBundle mainBundle] pathForResource:@"metal_acc_kernels" ofType:@"metallib"];
		if (b) [paths addObject:b];
		NSString *exe = [[NSProcessInfo processInfo] arguments][0];
		[paths addObject:[[exe stringByDeletingLastPathComponent] stringByAppendingPathComponent:name]];
		[paths addObject:name];
		for (NSString *p in paths)
		{
			if (![[NSFileManager defaultManager] fileExistsAtPath:p]) continue;
			NSError *err = nil;
			id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
			if (lib) { if (verbose) printf("Metal ACC: kernels %s\n", [p UTF8String]); return lib; }
		}
		if (verbose) printf("Metal ACC: metal_acc_kernels.metallib not found beside the executable\n");
		return nil;
	}

	void run(id<MTLComputePipelineState> ps, MTLSize grid, void (^bind)(id<MTLComputeCommandEncoder>))
	{
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		[enc setComputePipelineState:ps];
		bind(enc);
		NSUInteger w = ps.threadExecutionWidth;
		NSUInteger h = grid.height > 1 ? MAX((NSUInteger)1, ps.maxTotalThreadsPerThreadgroup / w) : 1;
		if (h > 8) h = 8;
		[enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
		[enc endEncoding];
		[cb commit];
		danu_metal_wait(cb);
	}

	void encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, MTLSize grid)
	{
		[enc setComputePipelineState:ps];
		NSUInteger w = ps.threadExecutionWidth;
		NSUInteger h = grid.height > 1 ? MAX((NSUInteger)1, ps.maxTotalThreadsPerThreadgroup / w) : 1;
		if (h > 8) h = 8;
		[enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
	}

	NUMERIC_TYPE reduce_seg()
	{
		const float *s = (const float *)[bSeg contents];
		NUMERIC_TYPE Hmax = C(0.0);
		for (size_t k = 0; k < (size_t)nseg * Par->ysz; k++) Hmax = getmax(Hmax, s[k]);
		return Hmax;
	}

	void set_params(const DanuAccParams &P)
	{
		memcpy([bParams contents], &P, sizeof(DanuAccParams));
	}

public:
	MetalAccBackend(Pars *p, Arrays *a, int verbose) : Par(p), Arr(a), ok(true), max_ready(false), pending(false)
	{
		device = MTLCreateSystemDefaultDevice();
		if (!device || !device.hasUnifiedMemory) { ok = false; return; }
		queue = [device newCommandQueue];
		id<MTLLibrary> lib = load_library(device, verbose);
		if (!queue || !lib) { ok = false; return; }
		psMax = pipe(lib, "acc_segment_max_h", verbose);
		psFx = pipe(lib, "acc_faces_x", verbose);
		psFy = pipe(lib, "acc_faces_y", verbose);
		psH = pipe(lib, "acc_update_h", verbose);
		psQs = pipe(lib, "acc_update_qs", verbose);
		psMaxima = pipe(lib, "acc_maxima", verbose);
		psDry = pipe(lib, "acc_dry_candidates", verbose);
		if (!ok) return;

		const size_t nc = (size_t)Par->xsz * Par->ysz;
		const size_t nq = (size_t)(Par->xsz + 1) * (Par->ysz + 1);
		const size_t F = sizeof(NUMERIC_TYPE);
		bDummy = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
		bParams = [device newBufferWithLength:sizeof(DanuAccParams) options:MTLResourceStorageModeShared];
		nseg = (uint32_t)((Par->xsz + kSegLen - 1) / kSegLen);
		bSeg = [device newBufferWithLength:sizeof(float) * nseg * Par->ysz options:MTLResourceStorageModeShared];
		bParamsQ = [device newBufferWithLength:sizeof(DanuAccParams) options:MTLResourceStorageModeShared];
		bCount = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
		bList = [device newBufferWithLength:sizeof(int) * nc options:MTLResourceStorageModeShared];
		max_ready = false;
		{
			DanuAccParams Q; memset(&Q, 0, sizeof Q);
			Q.xsz = Par->xsz; Q.ysz = Par->ysz; Q.dA = Par->dA;
			memcpy([bParamsQ contents], &Q, sizeof Q);
		}

		bDEM = move((void **)&Arr->DEM, nc * F);
		bH = move((void **)&Arr->H, nc * F);
		bMask = move((void **)&Arr->ChanMask, nc * sizeof(int));
		bN = move((void **)&Arr->Manningsn, nc * F);
		bQx = move((void **)&Arr->Qx, nq * F);
		bQy = move((void **)&Arr->Qy, nq * F);
		bQxold = move((void **)&Arr->Qxold, nq * F);
		bQyold = move((void **)&Arr->Qyold, nq * F);
		bVx = move((void **)&Arr->Vx, nq * F);
		bVy = move((void **)&Arr->Vy, nq * F);
		bMaxVx = move((void **)&Arr->maxVx, nq * F);
		bMaxVy = move((void **)&Arr->maxVy, nq * F);
		bInit = move((void **)&Arr->initHtm, nc * F);
		bTotal = move((void **)&Arr->totalHtm, nc * F);
		bMaxH = move((void **)&Arr->maxH, nc * F);
		bMaxHtm = move((void **)&Arr->maxHtm, nc * F);
		if (verbose) printf("Metal ACC: %s, %zu cells\n", [[device name] UTF8String], nc);
	}

	bool usable() const { return ok; }
	const char *name() const { return "the Metal GPU"; }

	NUMERIC_TYPE max_h()
	{
		if (max_ready) { max_ready = false; return reduce_seg(); }
		uint32_t seglen = kSegLen;
		run(psMax, MTLSizeMake(nseg, Par->ysz, 1), ^(id<MTLComputeCommandEncoder> e) {
			[e setBuffer:bParamsQ offset:0 atIndex:0];
			[e setBuffer:bH offset:0 atIndex:1];
			[e setBuffer:bMask offset:0 atIndex:2];
			[e setBuffer:bSeg offset:0 atIndex:3];
			[e setBytes:&seglen length:sizeof seglen atIndex:4];
		});
		return reduce_seg();
	}

	void faces(const DanuAccParams &P)
	{
		set_params(P);
		*(uint32_t *)[bCount contents] = 0;
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setBuffer:bParams offset:0 atIndex:0];
		[e setBuffer:bDEM offset:0 atIndex:1];
		[e setBuffer:bH offset:0 atIndex:2];
		[e setBuffer:bQxold offset:0 atIndex:3];
		[e setBuffer:bQyold offset:0 atIndex:4];
		[e setBuffer:bN offset:0 atIndex:5];
		[e setBuffer:bMask offset:0 atIndex:6];
		[e setBuffer:bQx offset:0 atIndex:7];
		[e setBuffer:bVx offset:0 atIndex:8];
		[e setBuffer:bMaxVx offset:0 atIndex:9];
		encode(e, psFx, MTLSizeMake(Par->xsz - 1, Par->ysz, 1));
		[e setBuffer:bQy offset:0 atIndex:7];
		[e setBuffer:bVy offset:0 atIndex:8];
		[e setBuffer:bMaxVy offset:0 atIndex:9];
		encode(e, psFy, MTLSizeMake(Par->xsz, Par->ysz - 1, 1));
		[e endEncoding];
		// candidates read every face, so they start after both face passes
		e = [cb computeCommandEncoder];
		[e setBuffer:bParams offset:0 atIndex:1];
		[e setBuffer:bH offset:0 atIndex:2];
		[e setBuffer:bQx offset:0 atIndex:3];
		[e setBuffer:bQy offset:0 atIndex:4];
		[e setBuffer:bCount offset:0 atIndex:5];
		[e setBuffer:bList offset:0 atIndex:6];
		encode(e, psDry, MTLSizeMake(Par->xsz, Par->ysz, 1));
		[e endEncoding];
		[cb commit];
		danu_metal_wait(cb);
	}

	void update_h(const DanuAccParams &P, int defer)
	{
		set_params(P);
		if (defer) { pending = true; return; }
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		encode_update_h(e);
		[e endEncoding];
		[cb commit];
		danu_metal_wait(cb);
	}

	void encode_update_h(id<MTLComputeCommandEncoder> e)
	{
		[e setBuffer:bParams offset:0 atIndex:0];
		[e setBuffer:bQx offset:0 atIndex:1];
		[e setBuffer:bQy offset:0 atIndex:2];
		[e setBuffer:bMask offset:0 atIndex:3];
		[e setBuffer:bH offset:0 atIndex:4];
		encode(e, psH, MTLSizeMake(Par->xsz, Par->ysz, 1));
	}

	void dry_check(NUMERIC_TYPE Tstep, NUMERIC_TYPE dA, NUMERIC_TYPE DepthThresh)
	{
		uint32_t n = *(uint32_t *)[bCount contents];
		if (n == 0) return;
		const int *list = (const int *)[bList contents];
		cand.assign(list, list + n);
		std::sort(cand.begin(), cand.end());
		const int xsz = Par->xsz;
		for (size_t k = 0; k < cand.size(); k++)
		{
			int p = cand[k];
			if (Arr->H[p] > DepthThresh)
				danu_dry_check_cell(p % xsz, p / xsz, xsz, Tstep, dA, Arr->H + p, Arr->Qx, Arr->Qy);
		}
	}

	void end_step(NUMERIC_TYPE dxinv, int do_maxima, NUMERIC_TYPE t, NUMERIC_TYPE Tstep, NUMERIC_TYPE DepthThresh)
	{
		float d = dxinv;
		MaximaArgs a = {t, Tstep, DepthThresh, NULLVAL, Par->xsz * Par->ysz};
		uint32_t seglen = kSegLen;
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e;
		if (pending)
		{
			// the deferred depth update goes first; bParams still holds its P
			e = [cb computeCommandEncoder];
			encode_update_h(e);
			[e endEncoding];
			pending = false;
		}
		e = [cb computeCommandEncoder];
		[e setBuffer:bParamsQ offset:0 atIndex:0];
		[e setBuffer:bQx offset:0 atIndex:1];
		[e setBuffer:bQy offset:0 atIndex:2];
		[e setBuffer:bQxold offset:0 atIndex:3];
		[e setBuffer:bQyold offset:0 atIndex:4];
		[e setBytes:&d length:sizeof d atIndex:5];
		encode(e, psQs, MTLSizeMake(Par->xsz + 1, Par->ysz + 1, 1));
		[e endEncoding];
		if (do_maxima)
		{
			e = [cb computeCommandEncoder];
			[e setBytes:&a length:sizeof a atIndex:0];
			[e setBuffer:bH offset:0 atIndex:1];
			[e setBuffer:bInit offset:0 atIndex:2];
			[e setBuffer:bTotal offset:0 atIndex:3];
			[e setBuffer:bMaxH offset:0 atIndex:4];
			[e setBuffer:bMaxHtm offset:0 atIndex:5];
			encode(e, psMaxima, MTLSizeMake(Par->xsz * Par->ysz, 1, 1));
			[e endEncoding];
		}
		e = [cb computeCommandEncoder];
		[e setBuffer:bParamsQ offset:0 atIndex:0];
		[e setBuffer:bH offset:0 atIndex:1];
		[e setBuffer:bMask offset:0 atIndex:2];
		[e setBuffer:bSeg offset:0 atIndex:3];
		[e setBytes:&seglen length:sizeof seglen atIndex:4];
		encode(e, psMax, MTLSizeMake(nseg, Par->ysz, 1));
		[e endEncoding];
		[cb commit];
		danu_metal_wait(cb);
		max_ready = true;
	}

	void finish()
	{
		for (size_t k = 0; k < moved.size(); k++)
		{
			memcpy(moved[k].orig, [moved[k].buf contents], moved[k].bytes);
			*moved[k].field = moved[k].orig;
		}
		moved.clear();
	}

	~MetalAccBackend() { finish(); }
};

} // namespace

DanuAccBackend *danu_make_metal_acc_backend(States *S, Pars *Par, Solver *Sol, Arrays *Arr, int verbose)
{
	(void)S; (void)Sol;
	if (sizeof(NUMERIC_TYPE) != 4)
	{
		printf("\nDanu: Metal ACC needs the single-precision build (config.float.cmake)\n");
		return NULL;
	}
	@autoreleasepool
	{
		MetalAccBackend *b = new MetalAccBackend(Par, Arr, verbose);
		if (b->usable()) return b;
		delete b;
		return NULL;
	}
}
