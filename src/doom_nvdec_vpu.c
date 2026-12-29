#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <pthread.h>
#include <immintrin.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/dynlink_cuviddec.h"
#include "ffnvcodec/dynlink_nvcuvid.h"
#include "nvdoom.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * NVDOOM-1080p: Hyper-Optimized 16-Register 1080p H.264 NVDEC VPU Engine
 *
 * Register Map (H.264 Level 5.1, max_num_ref_frames = 16, MMCO-6 writeback):
 *   R0  = LT_STENCIL  (4,096 1x1-px half-plane stencils + IN/OUT + 256 Z)
 *   R1  = LT_WALLS_0  (native DOOM.WAD walls + mips + 8px wrap gutters)
 *   R2  = CONST_255   (255 everywhere for 1x1-px ALU complement)
 *   R3  = LT_WALLS_1  (overflow DOOM.WAD walls + mips + 8px wrap gutters)
 *   R4  = Z_BUF       (live 1x1-px hardware Z-buffer on Z key)
 *   R5  = COLOR_BUF   (live 1x1-px hardware framebuffer)
 *   R6  = ALU_TMP
 *   R7  = LT_FLATS    (up to 48 DOOM.WAD 64x64 flats + mips + 8px gutters)
 *   R8  = LT_SPR_RGB  (DOOM.WAD enemies, pickups, barrels, 3x HUD weapons)
 *   R9  = LT_SPR_MSK  (1:1 aligned 1x1-px masks: 0=OPAQUE, 255=TRANSPARENT)
 *   R10 = LT_HUD      (6x DOOM.WAD STBAR, STTNUM, STFST faces, STKEYS, font)
 *   R11 = SCRATCH_TEX
 *   R12 = SCRATCH_A
 *   R13 = SCRATCH_B
 *   R14 = SCRATCH_MASK
 *   R15 = LT_SKY      (DOOM.WAD SKY1..SKY4 panoramic sky + HUD swatches)
 * ============================================================================ */

#define DW      NVDOOM_W
#define DH      NVDOOM_H
#define DMBW    NVDOOM_MBW
#define DMBH    NVDOOM_MBH
#define DTW     NVDOOM_TW
#define DTH     NVDOOM_TH
#define DNMBS   (DMBW * DMBH)
#define DNTILES (DTW * DTH)

#define ST_N_ANG   128
#define ST_N_DIST   32
#define ST_IN_X   1040
#define ST_IN_Y      0
#define ST_OUT_X  1056
#define ST_OUT_Y     0
#define ST_Z_Y     272
#define SPR_OUT_X 1904 /* Solid 16x16 255 swatch in R9 for transparent sprite background */
#define SPR_OUT_Y    0
#define MAX_OV_SLOTS 3

/* R10 LT_HUD layout inside dual 1920x448 bands */
#define HUD_STBAR_Y   0   /* 1920x192 (6x DOOM 320x32 STBAR) */
#define HUD_NUM_Y   192   /* 12x 64x80 (STTNUM0..9, %, -) at x=d*64 */
#define HUD_FACE_Y  192   /* 6x 144x176 (STFST0..5) at x=768 + k*144 */
#define HUD_KEY_Y   288   /* 3x 48x48 (STKEYS0..2) at x=k*48 */
#define HUD_FONT_X  160   /* 16 cols x 6 rows of 16x16 ASCII font -> 256x96 at (160, 288) */
#define HUD_FONT_Y  288
#define HUD_XHAIR_X 448   /* 16x16 crisp crosshair at (448, 288) */
#define HUD_XHAIR_Y 288

/* R15 LT_SKY layout inside dual 1920x448 bands */
#define SKY_H       384   /* 1920x384 seamless 3x vertical SKY1..4 panorama */
#define SKY_SWATCH_Y 400  /* 16x16 swatches at y=400: 0=dark_hud(0), 1=white(16), 2=red(32), 3=gold(48) */

typedef CUresult (*p_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*p_cuMemAllocHost_v2)(void **, size_t);
typedef CUresult (*p_cuMemFreeHost)(void *);
typedef CUresult (*p_cuMemcpy2D_v2)(const CUDA_MEMCPY2D *);
typedef CUresult (*p_cuvidCreateVideoParser)(CUvideoparser *, CUVIDPARSERPARAMS *);
typedef CUresult (*p_cuvidParseVideoData)(CUvideoparser, CUVIDSOURCEDATAPACKET *);
typedef CUresult (*p_cuvidDestroyVideoParser)(CUvideoparser);
typedef CUresult (*p_cuvidCreateDecoder)(CUvideodecoder *, CUVIDDECODECREATEINFO *);
typedef CUresult (*p_cuvidDecodePicture)(CUvideodecoder, CUVIDPICPARAMS *);
typedef CUresult (*p_cuvidMapVideoFrame64)(CUvideodecoder, int, unsigned long long *, unsigned int *, CUVIDPROCPARAMS *);
typedef CUresult (*p_cuvidUnmapVideoFrame64)(CUvideodecoder, unsigned long long);
typedef CUresult (*p_cuvidDestroyDecoder)(CUvideodecoder);

static double vpu_now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct { uint8_t *buf; size_t cap, len; uint64_t bb; int bc; } DBW;
static void dbw_init(DBW *b, size_t cap) { b->buf = (uint8_t *)malloc(cap); b->cap = cap; b->len = 0; b->bb = 0; b->bc = 0; }
static inline void dbw_flush(DBW *b) {
    if (__builtin_expect(b->len + 16 > b->cap, 0)) { b->cap = (b->cap + 65536) * 2; b->buf = (uint8_t *)realloc(b->buf, b->cap); }
    while (b->bc >= 8) { b->bc -= 8; b->buf[b->len++] = (uint8_t)((b->bb >> b->bc) & 0xFFu); }
}
static inline void dbw_bits(DBW *b, uint32_t v, int n) {
    b->bb = (b->bb << n) | ((uint64_t)v & ((1ULL << n) - 1ULL)); b->bc += n;
    if (b->bc >= 32) dbw_flush(b);
}
static inline void dbw_ue(DBW *b, uint32_t v) {
    uint32_t c = v + 1u; int bits = 31 - __builtin_clz(c);
    if (bits > 0) dbw_bits(b, 0, bits);
    dbw_bits(b, c, bits + 1);
}
static inline void dbw_se(DBW *b, int32_t v) { dbw_ue(b, (v <= 0) ? (uint32_t)(-2 * v) : (uint32_t)(2 * v - 1)); }
static inline void dbw_align(DBW *b) { dbw_flush(b); if (b->bc > 0) { dbw_bits(b, 0, 8 - b->bc); dbw_flush(b); } }
static inline void dbw_trail(DBW *b) { dbw_bits(b, 1, 1); dbw_align(b); }

/* Hyper-fast AVX2 32-byte zero-pair EPB scanner (100% H.264 spec-exact, ~20x faster than scalar!) */
static void dbw_append_nal_avx2(uint8_t **out, size_t *len, size_t *cap, uint8_t hdr,
                                const uint8_t *rbsp, size_t rlen) {
    size_t need = *len + 5 + rlen * 2 + 64;
    if (need > *cap) { *cap = need * 2; *out = (uint8_t *)realloc(*out, *cap); }
    uint8_t *p = *out + *len;
    *p++ = 0; *p++ = 0; *p++ = 0; *p++ = 1; *p++ = hdr;
    int z = 0;
    size_t i = 0;
    const __m256i vzero = _mm256_setzero_si256();
    while (i + 32 <= rlen) {
        if (z == 0) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(rbsp + i));
            uint32_t zm = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vzero));
            /* No adjacent zero bytes and last 2 bytes not zero => safe 32-byte straight copy! */
            if (((zm & (zm >> 1)) == 0u) && ((zm & 0xC0000000u) == 0u)) {
                _mm256_storeu_si256((__m256i *)p, v);
                p += 32; i += 32;
                continue;
            }
        }
        size_t end = i + 32;
        for (; i < end; i++) {
            uint8_t c = rbsp[i];
            if (z == 2 && c <= 3) { *p++ = 3; z = 0; }
            *p++ = c;
            z = (c == 0) ? (z + 1) : 0;
        }
    }
    for (; i < rlen; i++) {
        uint8_t c = rbsp[i];
        if (z == 2 && c <= 3) { *p++ = 3; z = 0; }
        *p++ = c;
        z = (c == 0) ? (z + 1) : 0;
    }
    *len = (size_t)(p - *out);
}

typedef struct { int16_t x, y; int8_t ref; } DMV4;
static inline int dmed3(int a, int b, int c) {
    if (a > b) { int t = a; a = b; b = t; }
    if (b > c) { b = c; if (a > b) b = a; }
    return b;
}
static inline void doom_mvp(const DMV4 *grid, int gw, int bx, int by, int bw4, int8_t ref, int *px, int *py) {
    int hasA = (bx > 0), hasB = (by > 0), hasC = (by > 0 && (bx + bw4) < gw);
    if (hasC) {
        int cur_mbx = bx >> 2, cur_mby = by >> 2;
        int c_mbx = (bx + bw4) >> 2, c_mby = (by - 1) >> 2;
        if (c_mby == cur_mby) {
            if (c_mbx > cur_mbx) hasC = 0;
            else if (c_mbx == cur_mbx) {
                int lx = bx & 3, ly = by & 3, clx = (bx + bw4) & 3, cly = (by - 1) & 3;
                int zc = ((ly & 2) << 2) | ((lx & 2) << 1) | ((ly & 1) << 1) | (lx & 1);
                int zn = ((cly & 2) << 2) | ((clx & 2) << 1) | ((cly & 1) << 1) | (clx & 1);
                if (zn >= zc) hasC = 0;
            }
        }
    }
    int cx_i = bx + bw4, cy_i = by - 1;
    if (!hasC && bx > 0 && by > 0) { hasC = 1; cx_i = bx - 1; cy_i = by - 1; }
    DMV4 mA = hasA ? grid[by * gw + (bx - 1)] : (DMV4){0, 0, -1};
    DMV4 mB = hasB ? grid[(by - 1) * gw + bx] : (DMV4){0, 0, -1};
    DMV4 mC = hasC ? grid[cy_i * gw + cx_i]   : (DMV4){0, 0, -1};
    if (!hasB && !hasC) { if (hasA && mA.ref >= 0) { *px = mA.x; *py = mA.y; } else { *px = 0; *py = 0; } return; }
    int eqA = (hasA && mA.ref == ref), eqB = (hasB && mB.ref == ref), eqC = (hasC && mC.ref == ref);
    if (eqA + eqB + eqC == 1) {
        if (eqA) { *px = mA.x; *py = mA.y; }
        else if (eqB) { *px = mB.x; *py = mB.y; }
        else { *px = mC.x; *py = mC.y; }
        return;
    }
    *px = dmed3(mA.x, mB.x, mC.x);
    *py = dmed3(mA.y, mB.y, mC.y);
}

typedef struct {
    int16_t ax_q, ay_q;
    uint8_t ref_idx; /* 0..4=R1 walls0, 5..9=R3 walls1, 10..14=R7 flats, 15=R15 sky */
    uint8_t solid_ok;
} BaseTile;

typedef struct {
    float    z;
    int16_t  ax_q, ay_q;
    uint16_t st0, st1;
    uint8_t  ref_idx;
    uint8_t  z_u8;
} OvSlot;

typedef struct {
    int16_t ax_q, ay_q;
    uint8_t light_lvl;
    uint8_t active;
} SprTile;

typedef struct {
    int16_t ax_q, ay_q;
    uint8_t mode; /* 0=R5 world, 1=R10 opaque HUD/STBAR/font, 2=R15 translucent dark bar */
} HudMb;

typedef struct {
    BaseTile *base_tile;
    uint8_t  *base_zu8;
    uint8_t  *ov_cnt;
    OvSlot   *ov_slots;
    SprTile  *spr_layer[2];
    int       has_spr[2];
    int       max_ov_used;
    int       show_zbuf;
    DoomHudState hud;
    double    bin_ms;
    double    cavlc_ms;
    double    nvdec_ms;
    uint32_t  nvdec_ops;
    uint32_t  layers_exec;
    uint32_t  max_edge_mbs;
} VpuJob;

struct DoomNvdecVPU {
    void *libcuda;
    void *libcuvid;
    CUcontext cu_ctx;
    p_cuCtxSetCurrent cuCtxSetCurrent;
    p_cuMemAllocHost_v2 cuMemAllocHost;
    p_cuMemFreeHost cuMemFreeHost;
    p_cuMemcpy2D_v2 cuMemcpy2D;
    p_cuvidCreateVideoParser cuvidCreateParser;
    p_cuvidParseVideoData cuvidParse;
    p_cuvidDestroyVideoParser cuvidDestroyParser;
    p_cuvidCreateDecoder cuvidCreateDec;
    p_cuvidDecodePicture cuvidDecode;
    p_cuvidMapVideoFrame64 cuvidMap;
    p_cuvidUnmapVideoFrame64 cuvidUnmap;
    p_cuvidDestroyDecoder cuvidDestroyDec;

    CUvideoparser parser;
    CUvideodecoder dec;
    uint8_t *h_out_y[2], *h_out_uv[2];
    int cur_out_slot;
    int capture_next;
    int sabotage;
    int level_uploaded;
    int r0_uploaded;

    DBW bw;
    uint8_t *nal; size_t nal_cap;
    DMV4 *grid_l0, *grid_l1;
    uint32_t seq;

    /* Atlas placement tables for active map */
    AtlasTex wall_atlas[NVDOOM_MAX_WALL_TEX];
    int      n_walls;
    AtlasTex flat_atlas[NVDOOM_MAX_FLATS];
    int      n_flats;
    AtlasTex spr_atlas[NVDOOM_MAX_SPRITES];
    int      n_sprites;

    /* Main-thread binning scratch (never touched by NVDEC worker!) */
    float    *int_z;
    float    *ctr_z;
    BaseTile *ctr_tile;
    uint8_t  *ctr_zu8;
    uint8_t  *seam_cnt;

    /* Double-buffered VPU jobs for Concurrent NVENC+Bin (Main) || CAVLC+NVDEC (Worker)! */
    VpuJob    jobs[2];
    VpuJob   *active_job; /* Read by NVDEC worker during execution */
    HudMb    *hud_mbs;

    /* Dedicated NVDEC worker thread */
    pthread_t       worker_th;
    pthread_mutex_t mtx;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    int             worker_started;
    int             worker_quit;
    int             worker_busy;
    int             worker_slot;
    int             has_prev;
    int             prev_slot;
    int             next_slot;

    /* Precomputed bit-aligned 8160-MB B_Bi_16x16 ALU body (1.124 ms/op!) */
    uint8_t bi_body[8][11264];
    size_t  bi_body_len[8];
};

static int CUDAAPI dvpu_cb_seq(void *ud, CUVIDEOFORMAT *f) {
    DoomNvdecVPU *v = (DoomNvdecVPU *)ud;
    if (v->dec) return 20;
    CUVIDDECODECREATEINFO ci; memset(&ci, 0, sizeof(ci));
    ci.ulWidth = f->coded_width; ci.ulHeight = f->coded_height;
    ci.ulNumDecodeSurfaces = 20;
    ci.CodecType = f->codec; ci.ChromaFormat = f->chroma_format;
    ci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    ci.ulMaxWidth = f->coded_width; ci.ulMaxHeight = f->coded_height;
    ci.display_area.right = DW; ci.display_area.bottom = DH;
    ci.OutputFormat = cudaVideoSurfaceFormat_NV12;
    ci.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    ci.ulTargetWidth = DW; ci.ulTargetHeight = DH;
    ci.ulNumOutputSurfaces = 2;
    if (v->cuvidCreateDec(&v->dec, &ci) != CUDA_SUCCESS) {
        fprintf(stderr, "[nvdoom_vpu] cuvidCreateDecoder failed\n"); return 0;
    }
    return 20;
}

static int CUDAAPI dvpu_cb_dec(void *ud, CUVIDPICPARAMS *p) {
    DoomNvdecVPU *v = (DoomNvdecVPU *)ud;
    CUresult r = v->cuvidDecode(v->dec, p);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "[nvdoom_vpu] cuvidDecodePicture FAILED rc=%d\n", (int)r); return 0; }
    return 1;
}

static int CUDAAPI dvpu_cb_disp(void *ud, CUVIDPARSERDISPINFO *d) {
    DoomNvdecVPU *v = (DoomNvdecVPU *)ud;
    if (!v->capture_next) return 1;
    CUVIDPROCPARAMS pp; memset(&pp, 0, sizeof(pp)); pp.progressive_frame = 1;
    unsigned long long dp = 0; unsigned int pitch = 0;
    if (v->cuvidMap(v->dec, d->picture_index, &dp, &pitch, &pp) != CUDA_SUCCESS) return 0;
    int slot = v->cur_out_slot;
    CUDA_MEMCPY2D cp; memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = (CUdeviceptr)dp; cp.srcPitch = pitch;
    cp.dstMemoryType = CU_MEMORYTYPE_HOST; cp.dstHost = v->h_out_y[slot]; cp.dstPitch = DW;
    cp.WidthInBytes = DW; cp.Height = DH; v->cuMemcpy2D(&cp);
    cp.srcDevice = (CUdeviceptr)(dp + (size_t)pitch * DH); cp.dstHost = v->h_out_uv[slot]; cp.dstPitch = DW;
    cp.Height = DH / 2; v->cuMemcpy2D(&cp);
    v->cuvidUnmap(v->dec, dp);
    if (v->sabotage) {
        memset(v->h_out_y[slot], 0, (size_t)DW * DH);
        memset(v->h_out_uv[slot], 128, (size_t)DW * (DH / 2));
    }
    return 1;
}

static void execute_vpu_job(DoomNvdecVPU *v, int slot);

static void *vpu_worker_fn(void *arg) {
    DoomNvdecVPU *v = (DoomNvdecVPU *)arg;
    if (v->cuCtxSetCurrent && v->cu_ctx) v->cuCtxSetCurrent(v->cu_ctx);
    pthread_mutex_lock(&v->mtx);
    for (;;) {
        while (!v->worker_busy && !v->worker_quit) pthread_cond_wait(&v->cv_work, &v->mtx);
        if (v->worker_quit) break;
        int slot = v->worker_slot;
        pthread_mutex_unlock(&v->mtx);

        execute_vpu_job(v, slot);

        pthread_mutex_lock(&v->mtx);
        v->worker_busy = 0;
        pthread_cond_signal(&v->cv_done);
    }
    pthread_mutex_unlock(&v->mtx);
    return NULL;
}

void doom_vpu_flush(DoomNvdecVPU *v) {
    if (!v || !v->worker_started) return;
    pthread_mutex_lock(&v->mtx);
    while (v->worker_busy) pthread_cond_wait(&v->cv_done, &v->mtx);
    v->has_prev = 0;
    pthread_mutex_unlock(&v->mtx);
}

DoomNvdecVPU *doom_vpu_create(void *libcuda, CUcontext cu_ctx) {
    DoomNvdecVPU *v = (DoomNvdecVPU *)calloc(1, sizeof(DoomNvdecVPU));
    if (!v) return NULL;
    v->libcuda = libcuda;
    v->cu_ctx = cu_ctx;
    v->cuCtxSetCurrent = (p_cuCtxSetCurrent)dlsym(libcuda, "cuCtxSetCurrent");
    v->cuMemAllocHost  = (p_cuMemAllocHost_v2)dlsym(libcuda, "cuMemAllocHost_v2");
    v->cuMemFreeHost   = (p_cuMemFreeHost)dlsym(libcuda, "cuMemFreeHost");
    v->cuMemcpy2D      = (p_cuMemcpy2D_v2)dlsym(libcuda, "cuMemcpy2D_v2");

    v->libcuvid = dlopen("libnvcuvid.so.1", RTLD_LAZY);
    if (!v->libcuvid) { free(v); return NULL; }
    v->cuvidCreateParser  = (p_cuvidCreateVideoParser)dlsym(v->libcuvid, "cuvidCreateVideoParser");
    v->cuvidParse         = (p_cuvidParseVideoData)dlsym(v->libcuvid, "cuvidParseVideoData");
    v->cuvidDestroyParser = (p_cuvidDestroyVideoParser)dlsym(v->libcuvid, "cuvidDestroyVideoParser");
    v->cuvidCreateDec     = (p_cuvidCreateDecoder)dlsym(v->libcuvid, "cuvidCreateDecoder");
    v->cuvidDecode        = (p_cuvidDecodePicture)dlsym(v->libcuvid, "cuvidDecodePicture");
    v->cuvidMap           = (p_cuvidMapVideoFrame64)dlsym(v->libcuvid, "cuvidMapVideoFrame64");
    v->cuvidUnmap         = (p_cuvidUnmapVideoFrame64)dlsym(v->libcuvid, "cuvidUnmapVideoFrame64");
    v->cuvidDestroyDec    = (p_cuvidDestroyDecoder)dlsym(v->libcuvid, "cuvidDestroyDecoder");

    dbw_init(&v->bw, 1024 * 1024);
    v->nal_cap = 1024 * 1024;
    v->nal = (uint8_t *)malloc(v->nal_cap);
    size_t gn = (size_t)DTW * (DMBH * 4);
    v->grid_l0 = (DMV4 *)calloc(gn, sizeof(DMV4));
    v->grid_l1 = (DMV4 *)calloc(gn, sizeof(DMV4));

    v->int_z    = (float *)malloc((size_t)DNTILES * sizeof(float));
    v->ctr_z    = (float *)malloc((size_t)DNTILES * sizeof(float));
    v->ctr_tile = (BaseTile *)malloc((size_t)DNTILES * sizeof(BaseTile));
    v->ctr_zu8  = (uint8_t *)malloc((size_t)DNTILES);
    v->seam_cnt = (uint8_t *)malloc((size_t)DNTILES);
    v->hud_mbs  = (HudMb *)malloc((size_t)DNMBS * sizeof(HudMb));

    for (int s = 0; s < 2; s++) {
        v->jobs[s].base_tile    = (BaseTile *)malloc((size_t)DNTILES * sizeof(BaseTile));
        v->jobs[s].base_zu8     = (uint8_t *)malloc((size_t)DNTILES);
        v->jobs[s].ov_cnt       = (uint8_t *)malloc((size_t)DNTILES);
        v->jobs[s].ov_slots     = (OvSlot *)malloc((size_t)DNTILES * MAX_OV_SLOTS * sizeof(OvSlot));
        v->jobs[s].spr_layer[0] = (SprTile *)malloc((size_t)DNTILES * sizeof(SprTile));
        v->jobs[s].spr_layer[1] = (SprTile *)malloc((size_t)DNTILES * sizeof(SprTile));
        if (v->cuMemAllocHost((void **)&v->h_out_y[s], (size_t)DW * DH) != CUDA_SUCCESS)
            v->h_out_y[s] = (uint8_t *)malloc((size_t)DW * DH);
        if (v->cuMemAllocHost((void **)&v->h_out_uv[s], (size_t)DW * (DH / 2)) != CUDA_SUCCESS)
            v->h_out_uv[s] = (uint8_t *)malloc((size_t)DW * (DH / 2));
    }

    for (int off = 0; off < 8; off++) {
        DBW tb; dbw_init(&tb, 16384);
        if (off > 0) dbw_bits(&tb, 0, off);
        for (int i = 0; i < DNMBS; i++) dbw_bits(&tb, 0x49Fu, 11);
        dbw_trail(&tb);
        memcpy(v->bi_body[off], tb.buf, tb.len);
        v->bi_body_len[off] = tb.len;
        free(tb.buf);
    }

    CUVIDPARSERPARAMS pp; memset(&pp, 0, sizeof(pp));
    pp.CodecType = cudaVideoCodec_H264;
    pp.ulMaxNumDecodeSurfaces = 20; pp.ulMaxDisplayDelay = 0;
    pp.pUserData = v;
    pp.pfnSequenceCallback = dvpu_cb_seq;
    pp.pfnDecodePicture = dvpu_cb_dec;
    pp.pfnDisplayPicture = dvpu_cb_disp;
    if (v->cuvidCreateParser(&v->parser, &pp) != CUDA_SUCCESS) { doom_vpu_destroy(v); return NULL; }

    pthread_mutex_init(&v->mtx, NULL);
    pthread_cond_init(&v->cv_work, NULL);
    pthread_cond_init(&v->cv_done, NULL);
    if (pthread_create(&v->worker_th, NULL, vpu_worker_fn, v) == 0) v->worker_started = 1;
    return v;
}

void doom_vpu_destroy(DoomNvdecVPU *v) {
    if (!v) return;
    if (v->worker_started) {
        pthread_mutex_lock(&v->mtx);
        while (v->worker_busy) pthread_cond_wait(&v->cv_done, &v->mtx);
        v->worker_quit = 1;
        pthread_cond_signal(&v->cv_work);
        pthread_mutex_unlock(&v->mtx);
        pthread_join(v->worker_th, NULL);
        pthread_mutex_destroy(&v->mtx);
        pthread_cond_destroy(&v->cv_work);
        pthread_cond_destroy(&v->cv_done);
    }
    if (v->parser) v->cuvidDestroyParser(v->parser);
    if (v->dec) v->cuvidDestroyDec(v->dec);
    for (int s = 0; s < 2; s++) {
        if (v->h_out_y[s]) v->cuMemFreeHost(v->h_out_y[s]);
        if (v->h_out_uv[s]) v->cuMemFreeHost(v->h_out_uv[s]);
        free(v->jobs[s].base_tile); free(v->jobs[s].base_zu8);
        free(v->jobs[s].ov_cnt); free(v->jobs[s].ov_slots);
        free(v->jobs[s].spr_layer[0]); free(v->jobs[s].spr_layer[1]);
    }
    free(v->int_z); free(v->ctr_z); free(v->ctr_tile); free(v->ctr_zu8); free(v->seam_cnt);
    free(v->hud_mbs); free(v->bw.buf); free(v->nal); free(v->grid_l0); free(v->grid_l1);
    if (v->libcuvid) dlclose(v->libcuvid);
    free(v);
}

void doom_vpu_set_sabotage(DoomNvdecVPU *v, int enable) { if (v) v->sabotage = enable ? 1 : 0; }
int  doom_vpu_get_sabotage(const DoomNvdecVPU *v) { return v ? v->sabotage : 0; }

static void dvpu_submit(DoomNvdecVPU *v, const uint8_t *bs, size_t len, int capture) {
    v->capture_next = capture;
    CUVIDSOURCEDATAPACKET pkt; memset(&pkt, 0, sizeof(pkt));
    pkt.flags = CUVID_PKT_ENDOFPICTURE;
    pkt.payload = bs; pkt.payload_size = (unsigned long)len;
    v->cuvidParse(v->parser, &pkt);
}

static void emit_sps_pps_l51(uint8_t **out, size_t *len, size_t *cap) {
    DBW b; dbw_init(&b, 256);
    dbw_bits(&b, 77, 8); dbw_bits(&b, 0, 8); dbw_bits(&b, 51, 8);
    dbw_ue(&b, 0); dbw_ue(&b, 4); dbw_ue(&b, 0); dbw_ue(&b, 4); dbw_ue(&b, 16);
    dbw_bits(&b, 0, 1); dbw_ue(&b, DMBW - 1); dbw_ue(&b, DMBH - 1);
    dbw_bits(&b, 1, 1); dbw_bits(&b, 1, 1);
    dbw_bits(&b, 1, 1); dbw_ue(&b, 0); dbw_ue(&b, 0); dbw_ue(&b, 0); dbw_ue(&b, 4);
    dbw_bits(&b, 1, 1); for (int i = 0; i < 8; i++) dbw_bits(&b, 0, 1);
    dbw_bits(&b, 1, 1); dbw_bits(&b, 1, 1);
    dbw_ue(&b, 0); dbw_ue(&b, 0); dbw_ue(&b, 11); dbw_ue(&b, 11);
    dbw_ue(&b, 0); dbw_ue(&b, 16); dbw_trail(&b);
    dbw_append_nal_avx2(out, len, cap, 0x67, b.buf, b.len); free(b.buf);

    dbw_init(&b, 128);
    dbw_ue(&b, 0); dbw_ue(&b, 0); dbw_bits(&b, 0, 1); dbw_bits(&b, 0, 1); dbw_ue(&b, 0);
    dbw_ue(&b, 15); dbw_ue(&b, 15);
    dbw_bits(&b, 1, 1); dbw_bits(&b, 1, 2);
    dbw_se(&b, 0); dbw_se(&b, 0); dbw_se(&b, 0);
    dbw_bits(&b, 1, 1); dbw_bits(&b, 0, 1); dbw_bits(&b, 0, 1); dbw_trail(&b);
    dbw_append_nal_avx2(out, len, cap, 0x68, b.buf, b.len); free(b.buf);
}

static void dvpu_upload_raw(DoomNvdecVPU *v, int reg, int is_idr,
                            const uint8_t *ypl, const uint8_t *cbpl, const uint8_t *crpl) {
    uint8_t *bs = NULL; size_t len = 0, cap = 0;
    if (is_idr) emit_sps_pps_l51(&bs, &len, &cap);
    DBW b; dbw_init(&b, 3500000);
    dbw_ue(&b, 0); dbw_ue(&b, 7); dbw_ue(&b, 0);
    dbw_bits(&b, v->seq & 255u, 8);
    if (is_idr) dbw_ue(&b, 0);
    dbw_bits(&b, (v->seq * 2u) & 255u, 8);
    if (is_idr) { dbw_bits(&b, 0, 1); dbw_bits(&b, 1, 1); }
    else { dbw_bits(&b, 1, 1); dbw_ue(&b, 4); dbw_ue(&b, 16); dbw_ue(&b, 6); dbw_ue(&b, (uint32_t)reg); dbw_ue(&b, 0); }
    dbw_se(&b, 0); dbw_ue(&b, 1);
    for (int mby = 0; mby < DMBH; mby++)
        for (int mbx = 0; mbx < DMBW; mbx++) {
            dbw_ue(&b, 25); dbw_align(&b);
            if (b.len + 512 > b.cap) { b.cap = (b.cap + 65536) * 2; b.buf = (uint8_t *)realloc(b.buf, b.cap); }
            for (int y = 0; y < 16; y++) { int py = mby*16+y; if (py>=DH) py=DH-1; memcpy(b.buf+b.len, ypl+(size_t)py*DW+mbx*16, 16); b.len+=16; }
            for (int y = 0; y < 8; y++)  { int cy = mby*8+y; if (cy>=DH/2) cy=DH/2-1; memcpy(b.buf+b.len, cbpl+(size_t)cy*(DW/2)+mbx*8, 8); b.len+=8; }
            for (int y = 0; y < 8; y++)  { int cy = mby*8+y; if (cy>=DH/2) cy=DH/2-1; memcpy(b.buf+b.len, crpl+(size_t)cy*(DW/2)+mbx*8, 8); b.len+=8; }
        }
    dbw_trail(&b);
    dbw_append_nal_avx2(&bs, &len, &cap, is_idr ? 0x65 : 0x61, b.buf, b.len); free(b.buf);
    dvpu_submit(v, bs, len, 0);
    free(bs);
    v->seq++;
}

static void dvpu_upload_dual_rgb(DoomNvdecVPU *v, int reg, const uint8_t *band_rgb) {
    uint8_t *ypl  = (uint8_t *)calloc((size_t)DW * DH, 1);
    uint8_t *cbpl = (uint8_t *)malloc((size_t)(DW / 2) * (DH / 2));
    uint8_t *crpl = (uint8_t *)malloc((size_t)(DW / 2) * (DH / 2));
    memset(cbpl, 128, (size_t)(DW / 2) * (DH / 2));
    memset(crpl, 128, (size_t)(DW / 2) * (DH / 2));

    const int bands[2] = { NVDOOM_BAND0_Y, NVDOOM_BAND1_Y };
    for (int bi = 0; bi < 2; bi++) {
        int by0 = bands[bi];
        for (int y = 0; y < NVDOOM_BAND_H; y++) {
            for (int x = 0; x < DW; x++) {
                const uint8_t *p = band_rgb + ((size_t)y * DW + x) * 3;
                uint8_t yy, cb, cr; doom_rgb_to_ycbcr(p[0], p[1], p[2], &yy, &cb, &cr);
                ypl[(size_t)(by0 + y) * DW + x] = yy;
            }
        }
        for (int y = 0; y < NVDOOM_BAND_H / 2; y++) {
            for (int x = 0; x < DW / 2; x++) {
                const uint8_t *p00 = band_rgb + ((size_t)(y*2+0)*DW + (x*2+0))*3;
                const uint8_t *p01 = band_rgb + ((size_t)(y*2+0)*DW + (x*2+1))*3;
                const uint8_t *p10 = band_rgb + ((size_t)(y*2+1)*DW + (x*2+0))*3;
                const uint8_t *p11 = band_rgb + ((size_t)(y*2+1)*DW + (x*2+1))*3;
                uint8_t r = (uint8_t)((p00[0]+p01[0]+p10[0]+p11[0]+2)>>2);
                uint8_t g = (uint8_t)((p00[1]+p01[1]+p10[1]+p11[1]+2)>>2);
                uint8_t b = (uint8_t)((p00[2]+p01[2]+p10[2]+p11[2]+2)>>2);
                uint8_t yy, cb, cr; doom_rgb_to_ycbcr(r, g, b, &yy, &cb, &cr);
                size_t co = (size_t)(by0 / 2 + y) * (DW / 2) + x;
                cbpl[co] = cb; crpl[co] = cr;
            }
        }
    }
    dvpu_upload_raw(v, reg, 0, ypl, cbpl, crpl);
    free(ypl); free(cbpl); free(crpl);
}

static void dvpu_upload_dual_mask(DoomNvdecVPU *v, int reg, const uint8_t *band_m) {
    uint8_t *ypl = (uint8_t *)malloc((size_t)DW * DH);
    uint8_t *cpl = (uint8_t *)malloc((size_t)(DW / 2) * (DH / 2));
    memset(ypl, 255, (size_t)DW * DH);
    memset(cpl, 255, (size_t)(DW / 2) * (DH / 2));
    const int bands[2] = { NVDOOM_BAND0_Y, NVDOOM_BAND1_Y };
    for (int bi = 0; bi < 2; bi++) {
        int by0 = bands[bi];
        memcpy(ypl + (size_t)by0 * DW, band_m, (size_t)DW * NVDOOM_BAND_H);
        for (int y = 0; y < NVDOOM_BAND_H / 2; y++) {
            for (int x = 0; x < DW / 2; x++) {
                /* Chroma opaque (0) only when >= 3 of 4 luma pixels are opaque -> zero 1-px color fringe! */
                int cnt0 = (band_m[(size_t)(y*2+0)*DW + x*2+0] == 0) +
                           (band_m[(size_t)(y*2+0)*DW + x*2+1] == 0) +
                           (band_m[(size_t)(y*2+1)*DW + x*2+0] == 0) +
                           (band_m[(size_t)(y*2+1)*DW + x*2+1] == 0);
                cpl[(size_t)(by0 / 2 + y) * (DW / 2) + x] = (cnt0 >= 3) ? 0 : 255;
            }
        }
    }
    dvpu_upload_raw(v, reg, 0, ypl, cpl, cpl);
    free(ypl); free(cpl);
}

/* Periodic-wrap RGB blit with -2px pre-pad & +8px post-pad (ZERO 6-tap FIR black bleed EVER!) */
static void blit_wrapped_mip(uint8_t *band, int dx0, int dy0, int mw, int mh,
                             const uint8_t *src, int sw, int sh) {
    for (int y = -2; y < mh + 8; y++) {
        int by = dy0 + y;
        if (by < 0 || by >= NVDOOM_BAND_H) continue;
        int wy = ((y % mh) + mh) % mh;
        int sy = (wy * sh) / mh;
        for (int x = -2; x < mw + 8; x++) {
            int bx = dx0 + x;
            if (bx < 0 || bx >= DW) continue;
            int wx = ((x % mw) + mw) % mw;
            int sx = (wx * sw) / mw;
            const uint8_t *sp = src + ((size_t)sy * sw + sx) * 3;
            uint8_t *dp = band + ((size_t)by * DW + bx) * 3;
            dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
        }
    }
}

/* Simple 8x8 bitmap font for crisp 16x16 top telemetry HUD on R10 */
static const uint8_t g_font5x7[96][7] = {
    {0,0,0,0,0,0,0},{4,4,4,4,4,0,4},{10,10,0,0,0,0,0},{10,31,10,10,31,10,0},
    {4,15,20,14,5,30,4},{24,25,2,4,8,19,3},{12,18,20,8,21,18,13},{4,4,0,0,0,0,0},
    {2,4,8,8,8,4,2},{8,4,2,2,2,4,8},{0,4,21,14,21,4,0},{0,4,4,31,4,4,0},
    {0,0,0,0,0,4,8},{0,0,0,31,0,0,0},{0,0,0,0,0,12,12},{1,1,2,4,8,16,16},
    {14,17,19,21,25,17,14},{4,12,4,4,4,4,14},{14,17,1,6,8,16,31},{14,17,1,6,1,17,14},
    {2,6,10,18,31,2,2},{31,16,30,1,1,17,14},{14,16,30,17,17,17,14},{31,1,2,4,8,8,8},
    {14,17,17,14,17,17,14},{14,17,17,15,1,2,12},{0,12,12,0,12,12,0},{0,12,12,0,12,4,8},
    {2,4,8,16,8,4,2},{0,0,31,0,31,0,0},{8,4,2,1,2,4,8},{14,17,1,2,4,0,4},
    {14,17,23,21,23,16,14},{14,17,17,31,17,17,17},{30,17,17,30,17,17,30},{14,17,16,16,16,17,14},
    {30,17,17,17,17,17,30},{31,16,16,30,16,16,31},{31,16,16,30,16,16,16},{14,17,16,23,17,17,14},
    {17,17,17,31,17,17,17},{14,4,4,4,4,4,14},{7,2,2,2,2,18,12},{17,18,20,24,20,18,17},
    {16,16,16,16,16,16,31},{17,27,21,21,17,17,17},{17,25,21,19,17,17,17},{14,17,17,17,17,17,14},
    {30,17,17,30,16,16,16},{14,17,17,17,21,18,13},{30,17,17,30,20,18,17},{14,17,16,14,1,17,14},
    {31,4,4,4,4,4,4},{17,17,17,17,17,17,14},{17,17,17,17,17,10,4},{17,17,17,21,21,27,17},
    {17,17,10,4,10,17,17},{17,17,10,4,4,4,4},{31,1,2,4,8,16,31},{14,8,8,8,8,8,14},
    {16,16,8,4,2,1,1},{14,2,2,2,2,2,14},{4,10,17,0,0,0,0},{0,0,0,0,0,0,31},
    {8,4,0,0,0,0,0},{0,0,14,1,15,17,15},{16,16,30,17,17,17,30},{0,0,14,16,16,17,14},
    {1,1,15,17,17,17,15},{0,0,14,17,31,16,14},{6,9,8,28,8,8,8},{0,0,15,17,15,1,14},
    {16,16,30,17,17,17,17},{4,0,12,4,4,4,14},{2,0,6,2,2,18,12},{16,16,18,20,24,20,18},
    {12,4,4,4,4,4,14},{0,0,26,21,21,21,17},{0,0,30,17,17,17,17},{0,0,14,17,17,17,14},
    {0,0,30,17,30,16,16},{0,0,15,17,15,1,1},{0,0,22,24,16,16,16},{0,0,14,16,14,1,30},
    {8,8,28,8,8,9,6},{0,0,17,17,17,17,15},{0,0,17,17,17,10,4},{0,0,17,21,21,21,10},
    {0,0,17,10,4,10,17},{0,0,17,17,15,1,14},{0,0,31,2,4,8,31},{6,4,4,8,4,4,6},
    {4,4,4,4,4,4,4},{12,4,4,2,4,4,12},{0,10,21,0,0,0,0},{0,0,0,0,0,0,0}
};

static void blit_patch_scaled(uint8_t *band, int bx0, int by0, int bw, int bh, const WadImage *img) {
    if (!img || !img->rgb || img->w <= 0 || img->h <= 0) return;
    for (int y = 0; y < bh; y++) {
        int dy = by0 + y; if (dy < 0 || dy >= NVDOOM_BAND_H) continue;
        int sy = (y * img->h) / bh;
        for (int x = 0; x < bw; x++) {
            int dx = bx0 + x; if (dx < 0 || dx >= DW) continue;
            int sx = (x * img->w) / bw;
            if (img->mask && img->mask[(size_t)sy * img->w + sx] != 0) continue;
            const uint8_t *sp = img->rgb + ((size_t)sy * img->w + sx) * 3;
            uint8_t *dp = band + ((size_t)dy * DW + dx) * 3;
            dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
        }
    }
}

/* Upload ALL 16 DPB Long-Term Atlases for the active DOOM.WAD level! */
void doom_vpu_upload_level(DoomNvdecVPU *v, const DoomWad *w) {
    if (!v || !w) return;
    doom_vpu_flush(v);

    /* 1. Upload R0 (LT_STENCIL) & R2 (CONST_255) once on startup */
    if (!v->r0_uploaded) {
        uint8_t *r0_y = (uint8_t *)calloc((size_t)DW * DH, 1);
        uint8_t *r0_c = (uint8_t *)calloc((size_t)(DW / 2) * (DH / 2), 1);
        uint8_t *c255_y = (uint8_t *)malloc((size_t)DW * DH);
        uint8_t *c255_c = (uint8_t *)malloc((size_t)(DW / 2) * (DH / 2));
        memset(c255_y, 255, (size_t)DW * DH);
        memset(c255_c, 255, (size_t)(DW / 2) * (DH / 2));

        const int bands[2] = { NVDOOM_BAND0_Y, NVDOOM_BAND1_Y };
        for (int bi = 0; bi < 2; bi++) {
            int by0 = bands[bi];
            for (int a = 0; a < ST_N_ANG; a++) {
                float th = (float)a * (float)(2.0 * M_PI / (double)ST_N_ANG);
                float ea = cosf(th), eb = sinf(th);
                for (int d = 0; d < ST_N_DIST; d++) {
                    float dist = -2.4f + (float)d * (4.8f / (float)(ST_N_DIST - 1));
                    int cx0 = a * 8 + 2, cy0 = by0 + d * 8 + 2;
                    for (int dy = -2; dy < 6; dy++) {
                        int sy = (dy < 0) ? 0 : (dy > 3 ? 3 : dy);
                        for (int dx = -2; dx < 6; dx++) {
                            int sx = (dx < 0) ? 0 : (dx > 3 ? 3 : dx);
                            float val = ea * ((float)sx - 1.5f) + eb * ((float)sy - 1.5f) + dist;
                            r0_y[(size_t)(cy0 + dy) * DW + (cx0 + dx)] = (val > 0.0f) ? 255 : 0;
                        }
                    }
                    int ccx0 = cx0 >> 1, ccy0 = cy0 >> 1;
                    for (int dy = -1; dy < 3; dy++) {
                        int sy = (dy < 0) ? 0 : (dy > 1 ? 1 : dy);
                        for (int dx = -1; dx < 3; dx++) {
                            int sx = (dx < 0) ? 0 : (dx > 1 ? 1 : dx);
                            float val = ea * ((float)(sx * 2) - 1.0f) + eb * ((float)(sy * 2) - 1.0f) + dist;
                            r0_c[(size_t)(ccy0 + dy) * (DW / 2) + (ccx0 + dx)] = (val > 0.0f) ? 255 : 0;
                        }
                    }
                }
            }
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++) {
                    r0_y[(size_t)(by0 + ST_IN_Y + y) * DW + (ST_IN_X + x)] = 0;
                    r0_y[(size_t)(by0 + ST_OUT_Y + y) * DW + (ST_OUT_X + x)] = 255;
                }
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++) {
                    r0_c[(size_t)((by0 + ST_IN_Y)/2 + y) * (DW/2) + (ST_IN_X/2 + x)] = 0;
                    r0_c[(size_t)((by0 + ST_OUT_Y)/2 + y) * (DW/2) + (ST_OUT_X/2 + x)] = 255;
                }
            for (int z = 0; z < 256; z++) {
                int zx = (z % 120) * 16, zy = by0 + ST_Z_Y + (z / 120) * 16;
                for (int y = 0; y < 16; y++) memset(r0_y + (size_t)(zy + y) * DW + zx, z, 16);
                for (int y = 0; y < 8; y++)  memset(r0_c + (size_t)(zy/2 + y) * (DW/2) + zx/2, z, 8);
            }
        }
        v->seq = 0;
        dvpu_upload_raw(v, 0, 1, r0_y, r0_c, r0_c);
        dvpu_upload_raw(v, 2, 0, c255_y, c255_c, c255_c);
        free(r0_y); free(r0_c); free(c255_y); free(c255_c);
        v->r0_uploaded = 1;
    }

    uint8_t *band0 = (uint8_t *)calloc((size_t)DW * NVDOOM_BAND_H * 3, 1);
    uint8_t *band1 = (uint8_t *)calloc((size_t)DW * NVDOOM_BAND_H * 3, 1);

    /* 2. Pack DOOM.WAD Wall Textures into R1 (LT_WALLS_0) + R3 (LT_WALLS_1) with +8px wrap gutters! */
    v->n_walls = w->n_walls;
    int reg_cur = 0, shelf_x = 4, shelf_y = 4, shelf_h = 0;
    for (int i = 0; i < w->n_walls; i++) {
        const WadImage *im = &w->wall_imgs[i];
        AtlasTex *at = &v->wall_atlas[i];
        memset(at, 0, sizeof(*at));
        at->orig_w = (uint16_t)im->w; at->orig_h = (uint16_t)im->h;
        int w0 = im->w, h0 = im->h;
        if (w0 > 128) w0 = 128; /* Cap rare 256-wide walls to crisp 128x128 so 64+ walls fit easily */
        if (h0 > 128) h0 = 128;
        int w1 = (w0 >= 32) ? (w0 / 2) : w0;
        int h1 = (h0 >= 32) ? (h0 / 2) : h0;
        int w2 = (w1 >= 16) ? (w1 / 2) : w1;
        int h2 = (h1 >= 16) ? (h1 / 2) : h1;
        /* Slot packs mip0 (w0 x h0) on left + mip1 (w1 x h1) & mip2 (w2 x h2) stacked on right! */
        int side_w = w1 + 12;
        int slot_w = (w0 + 12) + side_w;
        int slot_h = (h0 > (h1 + h2 + 12)) ? h0 : (h1 + h2 + 12);
        slot_h += 12;
        /* Align slot_w and slot_h to 4px for clean chroma alignment */
        slot_w = (slot_w + 3) & ~3;
        slot_h = (slot_h + 3) & ~3;

        if (shelf_x + slot_w + 4 > DW) {
            shelf_x = 4; shelf_y += shelf_h; shelf_h = 0;
        }
        if (shelf_y + slot_h + 4 > NVDOOM_BAND_H) {
            if (reg_cur == 0) { reg_cur = 1; shelf_x = 4; shelf_y = 4; shelf_h = 0; }
            else { /* Reuse slot 0 if >64 walls */ *at = v->wall_atlas[0]; continue; }
        }
        uint8_t *dst = (reg_cur == 0) ? band0 : band1;
        at->reg_slot = (uint8_t)reg_cur;
        at->num_mips = 3;
        at->mx[0] = (uint16_t)shelf_x;              at->my[0] = (uint16_t)shelf_y;            at->mw[0] = (uint16_t)w0; at->mh[0] = (uint16_t)h0;
        at->mx[1] = (uint16_t)(shelf_x + w0 + 12);  at->my[1] = (uint16_t)shelf_y;            at->mw[1] = (uint16_t)w1; at->mh[1] = (uint16_t)h1;
        at->mx[2] = (uint16_t)(shelf_x + w0 + 12);  at->my[2] = (uint16_t)(shelf_y + h1 + 12);at->mw[2] = (uint16_t)w2; at->mh[2] = (uint16_t)h2;
        blit_wrapped_mip(dst, at->mx[0], at->my[0], w0, h0, im->rgb, im->w, im->h);
        blit_wrapped_mip(dst, at->mx[1], at->my[1], w1, h1, im->rgb, im->w, im->h);
        blit_wrapped_mip(dst, at->mx[2], at->my[2], w2, h2, im->rgb, im->w, im->h);
        shelf_x += slot_w;
        if (slot_h > shelf_h) shelf_h = slot_h;
    }
    dvpu_upload_dual_rgb(v, 1, band0); /* R1 = LT_WALLS_0 */
    dvpu_upload_dual_rgb(v, 3, band1); /* R3 = LT_WALLS_1 */

    /* 3. Pack up to 48 DOOM.WAD 64x64 Flats into R7 (LT_FLATS) with 64/32/16/8 mips + 8px wrap gutters! */
    memset(band0, 0, (size_t)DW * NVDOOM_BAND_H * 3);
    v->n_flats = w->n_flats;
    for (int i = 0; i < w->n_flats && i < 48; i++) {
        const WadImage *im = &w->flat_imgs[i];
        AtlasTex *at = &v->flat_atlas[i];
        memset(at, 0, sizeof(*at));
        int col = i % 16, row = i / 16;
        int ox = col * 120 + 4, oy = row * 148 + 4;
        at->reg_slot = 2; at->num_mips = 4; at->orig_w = 64; at->orig_h = 64;
        at->mx[0] = (uint16_t)ox;        at->my[0] = (uint16_t)oy;        at->mw[0] = 64; at->mh[0] = 64;
        at->mx[1] = (uint16_t)(ox + 76); at->my[1] = (uint16_t)oy;        at->mw[1] = 32; at->mh[1] = 32;
        at->mx[2] = (uint16_t)(ox + 76); at->my[2] = (uint16_t)(oy + 44); at->mw[2] = 16; at->mh[2] = 16;
        at->mx[3] = (uint16_t)ox;        at->my[3] = (uint16_t)(oy + 76); at->mw[3] = 32; at->mh[3] = 16; /* grazing flat! */
        blit_wrapped_mip(band0, at->mx[0], at->my[0], 64, 64, im->rgb, 64, 64);
        blit_wrapped_mip(band0, at->mx[1], at->my[1], 32, 32, im->rgb, 64, 64);
        blit_wrapped_mip(band0, at->mx[2], at->my[2], 16, 16, im->rgb, 64, 64);
        blit_wrapped_mip(band0, at->mx[3], at->my[3], 32, 16, im->rgb, 64, 64);
    }
    dvpu_upload_dual_rgb(v, 7, band0); /* R7 = LT_FLATS */

    /* 4. Pack DOOM.WAD Sprites & Weapons into R8 (LT_SPR_RGB) + R9 (LT_SPR_MSK) 1:1 aligned! */
    memset(band0, 0, (size_t)DW * NVDOOM_BAND_H * 3);
    uint8_t *band_m = (uint8_t *)malloc((size_t)DW * NVDOOM_BAND_H);
    memset(band_m, 255, (size_t)DW * NVDOOM_BAND_H); /* 255 = TRANSPARENT everywhere */
    v->n_sprites = w->n_sprites;
    shelf_x = 4; shelf_y = 4; shelf_h = 0;
    for (int i = 0; i < w->n_sprites; i++) {
        const WadImage *im = &w->spr_imgs[i];
        AtlasTex *at = &v->spr_atlas[i];
        memset(at, 0, sizeof(*at));
        at->reg_slot = 3; at->orig_w = (uint16_t)im->w; at->orig_h = (uint16_t)im->h;
        at->left_off = (int16_t)im->left_off; at->top_off = (int16_t)im->top_off;

        /* Pack weapons at crisp 3x and active map monsters/barrels/pickups at 2x (+ 1x far mip!) */
        int is_weap = (strncmp(im->name, "PUNG", 4) == 0 || strncmp(im->name, "PISG", 4) == 0 ||
                       strncmp(im->name, "PISF", 4) == 0 || strncmp(im->name, "SHTG", 4) == 0 ||
                       strncmp(im->name, "SHTF", 4) == 0 || strncmp(im->name, "CHGG", 4) == 0 ||
                       strncmp(im->name, "CHGF", 4) == 0);
        int sc = is_weap ? 3 : 2;
        int pw = im->w * sc, ph = im->h * sc;
        if (pw > 300) pw = 300;
        if (ph > 212) ph = 212;
        int has_m1 = (!is_weap && im->w >= 16 && im->h >= 16);
        int pw1 = im->w, ph1 = im->h;
        int tot_w = has_m1 ? (pw + 12 + pw1 + 12) : (pw + 12);
        int sw_pad = (tot_w + 3) & ~3;
        int sh_pad = ((ph + 12) + 3) & ~3;

        if (shelf_x + sw_pad > DW - 24) { shelf_x = 4; shelf_y += shelf_h; shelf_h = 0; }
        if (shelf_y + sh_pad > NVDOOM_BAND_H - 4) {
            pw = im->w; ph = im->h; has_m1 = 0;
            sw_pad = ((pw + 12) + 3) & ~3; sh_pad = ((ph + 12) + 3) & ~3;
            if (shelf_x + sw_pad > DW - 24) { shelf_x = 4; shelf_y += shelf_h; shelf_h = 0; }
            if (shelf_y + sh_pad > NVDOOM_BAND_H - 4) { at->num_mips = 0; continue; }
        }

        at->num_mips = has_m1 ? 2 : 1;
        at->mx[0] = (uint16_t)shelf_x; at->my[0] = (uint16_t)shelf_y;
        at->mw[0] = (uint16_t)pw;      at->mh[0] = (uint16_t)ph;
        if (has_m1) {
            at->mx[1] = (uint16_t)(shelf_x + pw + 12); at->my[1] = (uint16_t)shelf_y;
            at->mw[1] = (uint16_t)pw1;                 at->mh[1] = (uint16_t)ph1;
        }

        for (int ml = 0; ml < at->num_mips; ml++) {
            int ox = at->mx[ml], oy = at->my[ml], cw = at->mw[ml], ch = at->mh[ml];
            for (int y = 0; y < ch; y++) {
                int sy = (y * im->h) / ch;
                for (int x = 0; x < cw; x++) {
                    int sx = (x * im->w) / cw;
                    size_t soff = (size_t)sy * im->w + sx;
                    size_t doff = (size_t)(oy + y) * DW + (ox + x);
                    if (!im->mask || im->mask[soff] == 0) {
                        band0[doff * 3 + 0] = im->rgb[soff * 3 + 0];
                        band0[doff * 3 + 1] = im->rgb[soff * 3 + 1];
                        band0[doff * 3 + 2] = im->rgb[soff * 3 + 2];
                        band_m[doff] = 0;
                    }
                }
            }
            for (int pass = 0; pass < 2; pass++) {
                for (int y = -1; y <= ch; y++) {
                    int py = oy + y; if (py < 0 || py >= NVDOOM_BAND_H) continue;
                    for (int x = -1; x <= cw; x++) {
                        int px = ox + x; if (px < 0 || px >= DW) continue;
                        size_t doff = (size_t)py * DW + px;
                        if (band_m[doff] == 0) continue;
                        int rs = 0, gs = 0, bs = 0, cnt = 0;
                        const int dx4[4] = {-1, 1, 0, 0}, dy4[4] = {0, 0, -1, 1};
                        for (int k = 0; k < 4; k++) {
                            int nx = px + dx4[k], ny = py + dy4[k];
                            if (nx >= ox && nx < ox + cw && ny >= oy && ny < oy + ch) {
                                size_t no = (size_t)ny * DW + nx;
                                if (band_m[no] == 0 || (band0[no*3] | band0[no*3+1] | band0[no*3+2])) {
                                    rs += band0[no*3]; gs += band0[no*3+1]; bs += band0[no*3+2]; cnt++;
                                }
                            }
                        }
                        if (cnt > 0) {
                            band0[doff*3+0] = (uint8_t)(rs / cnt);
                            band0[doff*3+1] = (uint8_t)(gs / cnt);
                            band0[doff*3+2] = (uint8_t)(bs / cnt);
                        }
                    }
                }
            }
        }

        shelf_x += sw_pad;
        if (sh_pad > shelf_h) shelf_h = sh_pad;
    }
    /* Solid transparent swatch at (SPR_OUT_X=1904, 0) in R9 is already 255! */
    dvpu_upload_dual_rgb(v, 8, band0);   /* R8 = LT_SPR_RGB */
    dvpu_upload_dual_mask(v, 9, band_m); /* R9 = LT_SPR_MSK */
    free(band_m);

    /* 5. Build R10 (LT_HUD): Genuine 6x DOOM.WAD STBAR + STTNUM0..9/%/- + STFST faces + STKEYS + Font! */
    memset(band0, 0, (size_t)DW * NVDOOM_BAND_H * 3);
    /* 5a. Upscale STBAR (320x32 -> 1920x192 exact 6x!) */
    blit_patch_scaled(band0, 0, HUD_STBAR_Y, 1920, 192, &w->stbar_img);
    /* 5b. Digit cells 64x80 preserving native STTNUM aspect ratio over matching STBAR grey panel! */
    for (int d = 0; d < 12; d++) {
        int bx = d * 64, by = HUD_NUM_Y;
        for (int y = 0; y < 80; y++)
            for (int x = 0; x < 64; x++) {
                const uint8_t *sp = band0 + ((size_t)(16 + y) * DW + 16 + x) * 3;
                uint8_t *dp = band0 + ((size_t)(by + y) * DW + bx + x) * 3;
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
        int dw = w->sttnum[d].w * 4; if (dw > 60) dw = 60;
        int dh = w->sttnum[d].h * 4; if (dh > 72) dh = 72;
        blit_patch_scaled(band0, bx + (64 - dw) / 2, by + (80 - dh) / 2, dw, dh, &w->sttnum[d]);
    }
    /* 5c. 6 Doomguy Mugshot Faces (144x176 = 9x11 MBs!) */
    for (int k = 0; k < 6; k++) {
        int bx = 768 + k * 144, by = HUD_FACE_Y;
        for (int y = 0; y < 176; y++)
            for (int x = 0; x < 144; x++) {
                uint8_t *dp = band0 + ((size_t)(by + y) * DW + bx + x) * 3;
                dp[0] = 48; dp[1] = 46; dp[2] = 44;
            }
        blit_patch_scaled(band0, bx + 6, by + 4, 132, 168, &w->stfst[k]);
    }
    /* 5d. Keycards (48x48) */
    for (int k = 0; k < 3; k++) {
        int bx = k * 48, by = HUD_KEY_Y;
        for (int y = 0; y < 48; y++)
            for (int x = 0; x < 48; x++) {
                uint8_t *dp = band0 + ((size_t)(by + y) * DW + bx + x) * 3;
                dp[0] = 28; dp[1] = 28; dp[2] = 32;
            }
        blit_patch_scaled(band0, bx + 8, by + 12, 32, 24, &w->stkeys[k]);
    }
    /* 5e. Crisp 16x16 ASCII Telemetry Font (white text on dark translucent-style slate) */
    for (int ch = 0; ch < 96; ch++) {
        int gx = HUD_FONT_X + (ch % 16) * 16;
        int gy = HUD_FONT_Y + (ch / 16) * 16;
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) {
                uint8_t *dp = band0 + ((size_t)(gy + y) * DW + gx + x) * 3;
                dp[0] = 18; dp[1] = 22; dp[2] = 30;
            }
        for (int row = 0; row < 7; row++) {
            uint8_t bits = g_font5x7[ch][row];
            for (int col = 0; col < 5; col++) {
                if ((bits >> (4 - col)) & 1u) {
                    for (int sy = 0; sy < 2; sy++)
                        for (int sx = 0; sx < 2; sx++) {
                            uint8_t *dp = band0 + ((size_t)(gy + 1 + row*2 + sy) * DW + gx + 3 + col*2 + sx) * 3;
                            dp[0] = 240; dp[1] = 244; dp[2] = 220;
                        }
                }
            }
        }
    }
    /* 5f. Crisp 16x16 Crosshair at (HUD_XHAIR_X, HUD_XHAIR_Y) */
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            uint8_t *dp = band0 + ((size_t)(HUD_XHAIR_Y + y) * DW + HUD_XHAIR_X + x) * 3;
            int on_h = (y >= 7 && y <= 8 && x >= 2 && x <= 13);
            int on_v = (x >= 7 && x <= 8 && y >= 2 && y <= 13);
            int out  = (y >= 6 && y <= 9 && x >= 1 && x <= 14) || (x >= 6 && x <= 9 && y >= 1 && y <= 14);
            if (on_h || on_v) { dp[0] = 60; dp[1] = 255; dp[2] = 80; }
            else if (out)     { dp[0] = 12; dp[1] = 12;  dp[2] = 12; }
            else              { dp[0] = 128; dp[1] = 128; dp[2] = 128; }
        }
    dvpu_upload_dual_rgb(v, 10, band0); /* R10 = LT_HUD */

    /* 6. Build R15 (LT_SKY): Genuine DOOM.WAD SKY1..4 panoramic sky (1920x384) + HUD swatches! */
    memset(band0, 0, (size_t)DW * NVDOOM_BAND_H * 3);
    if (w->sky_img.rgb && w->sky_img.w > 0 && w->sky_img.h > 0) {
        for (int y = 0; y < SKY_H; y++) {
            int sy = (y * w->sky_img.h) / SKY_H;
            for (int x = 0; x < DW; x++) {
                int sx = (x * w->sky_img.w / 768) % w->sky_img.w;
                const uint8_t *sp = w->sky_img.rgb + ((size_t)sy * w->sky_img.w + sx) * 3;
                uint8_t *dp = band0 + ((size_t)y * DW + x) * 3;
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
        }
    }
    const uint8_t sw_col[4][3] = { {12, 16, 24}, {245, 245, 245}, {220, 24, 24}, {240, 210, 60} };
    for (int s = 0; s < 4; s++)
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) {
                uint8_t *dp = band0 + ((size_t)(SKY_SWATCH_Y + y) * DW + s * 16 + x) * 3;
                dp[0] = sw_col[s][0]; dp[1] = sw_col[s][1]; dp[2] = sw_col[s][2];
            }
    dvpu_upload_dual_rgb(v, 15, band0); /* R15 = LT_SKY */

    free(band0); free(band1);
    v->level_uploaded = 1;
}

/* ============================================================================
 * Fastest 1-Slice Register-to-Register Vector ALU Op: B_Bi_16x16 (1.124 ms!)
 * ============================================================================ */
static void dvpu_bi_op(DoomNvdecVPU *v, int dst, int a, int breg, int L,
                       int w0, int o0, int w1, int o1, int capture,
                       double *cavlc_s, double *dec_s, uint32_t *ops) {
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    dbw_ue(b, 0); dbw_ue(b, 6); dbw_ue(b, 0);
    dbw_bits(b, v->seq & 255u, 8); dbw_bits(b, (v->seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_bits(b, 1, 1); dbw_ue(b, 0); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, (uint32_t)a); dbw_ue(b, 3);
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, (uint32_t)breg); dbw_ue(b, 3);
    dbw_ue(b, (uint32_t)L); dbw_ue(b, (uint32_t)L);
    dbw_bits(b, 1, 1); dbw_se(b, w0); dbw_se(b, o0);
    dbw_bits(b, 1, 1); dbw_se(b, w0); dbw_se(b, o0); dbw_se(b, w0); dbw_se(b, o0);
    dbw_bits(b, 1, 1); dbw_se(b, w1); dbw_se(b, o1);
    dbw_bits(b, 1, 1); dbw_se(b, w1); dbw_se(b, o1); dbw_se(b, w1); dbw_se(b, o1);
    dbw_bits(b, 1, 1); dbw_ue(b, 6); dbw_ue(b, (uint32_t)dst); dbw_ue(b, 0);
    dbw_se(b, 0); dbw_ue(b, 1);
    dbw_flush(b);
    int off = b->bc;
    size_t blen = v->bi_body_len[off];
    if (b->len + blen + 16 > b->cap) { b->cap = (b->len + blen + 65536) * 2; b->buf = (uint8_t *)realloc(b->buf, b->cap); }
    if (off == 0) memcpy(b->buf + b->len, v->bi_body[0], blen);
    else {
        uint8_t head = (uint8_t)((b->bb & ((1u << off) - 1u)) << (8 - off));
        b->buf[b->len] = head | v->bi_body[off][0];
        memcpy(b->buf + b->len + 1, v->bi_body[off] + 1, blen - 1);
    }
    b->len += blen; b->bc = 0; b->bb = 0;
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, capture);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cavlc_s += (t1 - t0); *dec_s += (t2 - t1);
}

static inline void dvpu_add_sat(DoomNvdecVPU *v, int d, int a, int b, double *cs, double *ds, uint32_t *ops) {
    dvpu_bi_op(v, d, a, b, 0, 2, 0, 2, -1, 0, cs, ds, ops);
}
static inline void dvpu_sub_sat(DoomNvdecVPU *v, int d, int a, int b, double *cs, double *ds, uint32_t *ops) {
    dvpu_bi_op(v, d, a, b, 0, 2, 0, -2, -1, 0, cs, ds, ops);
}

static inline void dvpu_tile_mv(int bx, int by, int ax_q, int ay_q, int *mvx, int *mvy) {
    int band_y = (by * 4 < 512) ? NVDOOM_BAND0_Y : NVDOOM_BAND1_Y;
    *mvx = ax_q - bx * 16;
    *mvy = band_y * 4 + ay_q - by * 16;
    if (*mvy < -2044) *mvy = -2044; else if (*mvy > 2044) *mvy = 2044;
    if (*mvx < -8188) *mvx = -8188; else if (*mvx > 8188) *mvx = 8188;
}
static inline void dvpu_stencil_mv(int bx, int by, uint16_t st, int *mvx, int *mvy) {
    int band_y = (by * 4 < 512) ? NVDOOM_BAND0_Y : NVDOOM_BAND1_Y;
    int sx, sy;
    if (st == 0xFFFFu)      { sx = ST_IN_X;  sy = ST_IN_Y; }
    else if (st == 0xFFFEu) { sx = ST_OUT_X; sy = ST_OUT_Y; }
    else                    { sx = ((int)(st >> 5)) * 8 + 2; sy = ((int)(st & 31u)) * 8 + 2; }
    *mvx = (sx - bx * 4) * 4;
    *mvy = (band_y + sy - by * 4) * 4;
}
static inline void dvpu_zswatch_mv(int bx, int by, uint8_t zu8, int *mvx, int *mvy) {
    int band_y = (by * 4 < 512) ? NVDOOM_BAND0_Y : NVDOOM_BAND1_Y;
    int zx = ((int)zu8 % 120) * 16, zy = ST_Z_Y + ((int)zu8 / 120) * 16;
    *mvx = (zx - bx * 4) * 4;
    *mvy = (band_y + zy - by * 4) * 4;
}

/* Emit 16-slot DOOM Sector-Light H.264 Weighted Prediction Table (L=6):
 *   0..4  -> R1 (LT_WALLS_0)  at 5 sector light levels [0.22..1.00]
 *   5..9  -> R3 (LT_WALLS_1)  at 5 sector light levels [0.22..1.00]
 *   10..14-> R7 (LT_FLATS)    at 5 sector light levels [0.22..1.00]
 *   15    -> R15 (LT_SKY)     at 1.00 */
static void emit_doom_world_wp_hdr(DBW *b, int dst_reg, uint32_t seq) {
    static const int lum_w[5] = { 16, 28, 42, 54, 64 };
    static const int chr_w[5] = { 28, 38, 48, 56, 64 };
    dbw_ue(b, 0); dbw_ue(b, 5); dbw_ue(b, 0);
    dbw_bits(b, seq & 255u, 8); dbw_bits(b, (seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_ue(b, 15);
    dbw_bits(b, 1, 1);
    for (int s = 0; s < 5; s++)  { dbw_ue(b, 2); dbw_ue(b, 1); }  /* R1 WALL0 */
    for (int s = 0; s < 5; s++)  { dbw_ue(b, 2); dbw_ue(b, 3); }  /* R3 WALL1 */
    for (int s = 0; s < 5; s++)  { dbw_ue(b, 2); dbw_ue(b, 7); }  /* R7 FLATS */
    dbw_ue(b, 2); dbw_ue(b, 15);                                   /* R15 SKY */
    dbw_ue(b, 3);
    dbw_ue(b, 6); dbw_ue(b, 6);
    for (int s = 0; s < 16; s++) {
        int lw = (s == 15) ? 64 : lum_w[s % 5];
        int cw = (s == 15) ? 64 : chr_w[s % 5];
        int co = 128 - 2 * cw; /* Keep neutral chroma centered at 128! */
        dbw_bits(b, 1, 1); dbw_se(b, lw); dbw_se(b, 0);
        dbw_bits(b, 1, 1); dbw_se(b, cw); dbw_se(b, co); dbw_se(b, cw); dbw_se(b, co);
    }
    dbw_bits(b, 1, 1); dbw_ue(b, 6); dbw_ue(b, (uint32_t)dst_reg); dbw_ue(b, 0);
    dbw_se(b, 0); dbw_ue(b, 1);
}

/* ============================================================================
 * 1. BASE Pass (Layer 0): All Walls (R1/R3) + Flats (R7) + SKY1..4 (R15) -> R5
 * ============================================================================ */
static void dvpu_emit_base_color(DoomNvdecVPU *v, double *cs, double *ds, uint32_t *ops) {
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    emit_doom_world_wp_hdr(b, 5, v->seq);
    DMV4 *g = v->grid_l0;
    const BaseTile *tiles = v->active_job->base_tile;

    /* Note: bottom 12 MB rows (y=888..1079) are 100% covered by DOOM STBAR -> P_SKIP! */
    int skip_run = 0;
    const int stbar_mby = 56; /* y = 56*16 = 896 (STBAR starts at y=888 -> MB 55 half, MB 56..67 full!) */

    for (int mby = 0; mby < DMBH; mby++) {
        for (int mbx = 0; mbx < DMBW; mbx++) {
            int bx0 = mbx * 4, by0 = mby * 4;
            if (mby >= stbar_mby) {
                skip_run++;
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++) g[(by0+dy)*DTW + bx0+dx] = (DMV4){0, 0, 0};
                continue;
            }
            dbw_ue(b, (uint32_t)skip_run); skip_run = 0;

            int ty0 = (by0 < DTH) ? by0 : (DTH - 1);
            const BaseTile *t00 = &tiles[ty0 * DTW + bx0];
            int uni16 = t00->solid_ok;
            if (uni16) {
                uint8_t r0 = t00->ref_idx;
                int ax0 = t00->ax_q, ay0 = t00->ay_q;
                for (int dy = 0; dy < 4 && uni16; dy++) {
                    int ty = by0 + dy; if (ty >= DTH) ty = DTH - 1;
                    for (int dx = 0; dx < 4; dx++) {
                        const BaseTile *t = &tiles[ty * DTW + bx0 + dx];
                        if (!t->solid_ok || t->ref_idx != r0 ||
                            t->ax_q != ax0 + dx * 16 || t->ay_q != ay0 + dy * 16) { uni16 = 0; break; }
                    }
                }
            }
            if (uni16) {
                int8_t ref = (int8_t)t00->ref_idx;
                int mx, my; dvpu_tile_mv(bx0, by0, t00->ax_q, t00->ay_q, &mx, &my);
                int px, py; doom_mvp(g, DTW, bx0, by0, 4, ref, &px, &py);
                dbw_ue(b, 0); dbw_ue(b, (uint32_t)ref);
                dbw_se(b, mx - px); dbw_se(b, my - py); dbw_ue(b, 0);
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++) g[(by0+dy)*DTW + bx0+dx] = (DMV4){(int16_t)mx, (int16_t)my, ref};
                continue;
            }

            int8_t r8[4]; int sub8[4];
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int ty = by0 + oy; if (ty >= DTH) ty = DTH - 1;
                const BaseTile *ta = &tiles[ty * DTW + bx0 + ox];
                r8[p8] = (int8_t)ta->ref_idx;
                int u8 = ta->solid_ok;
                for (int dy = 0; dy < 2 && u8; dy++) {
                    int tyy = by0 + oy + dy; if (tyy >= DTH) tyy = DTH - 1;
                    for (int dx = 0; dx < 2; dx++) {
                        const BaseTile *t = &tiles[tyy * DTW + bx0 + ox + dx];
                        if (!t->solid_ok || (int8_t)t->ref_idx != r8[p8] ||
                            t->ax_q != ta->ax_q + dx * 16 || t->ay_q != ta->ay_q + dy * 16) { u8 = 0; break; }
                    }
                }
                sub8[p8] = u8 ? 0 : 3;
            }
            dbw_ue(b, 3);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)sub8[p8]);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)r8[p8]);
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int8_t ref = r8[p8];
                if (sub8[p8] == 0) {
                    int bx = bx0 + ox, by = by0 + oy;
                    int ty = (by < DTH) ? by : (DTH - 1);
                    const BaseTile *t = &tiles[ty * DTW + bx];
                    int mx, my; dvpu_tile_mv(bx, by, t->ax_q, t->ay_q, &mx, &my);
                    int px, py; doom_mvp(g, DTW, bx, by, 2, ref, &px, &py);
                    dbw_se(b, mx - px); dbw_se(b, my - py);
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) g[(by+dy)*DTW + bx+dx] = (DMV4){(int16_t)mx, (int16_t)my, ref};
                } else {
                    for (int p4 = 0; p4 < 4; p4++) {
                        int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                        int ty = (by < DTH) ? by : (DTH - 1);
                        const BaseTile *t = &tiles[ty * DTW + bx];
                        int mx, my; dvpu_tile_mv(bx, by, t->ax_q, t->ay_q, &mx, &my);
                        int px, py; doom_mvp(g, DTW, bx, by, 1, ref, &px, &py);
                        dbw_se(b, mx - px); dbw_se(b, my - py);
                        g[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, ref};
                    }
                }
            }
            dbw_ue(b, 0);
        }
    }
    if (skip_run > 0) dbw_ue(b, (uint32_t)skip_run);
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 0);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
}

static void dvpu_emit_base_zbuf(DoomNvdecVPU *v, double *cs, double *ds, uint32_t *ops) {
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    dbw_ue(b, 0); dbw_ue(b, 5); dbw_ue(b, 0);
    dbw_bits(b, v->seq & 255u, 8); dbw_bits(b, (v->seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, 0); dbw_ue(b, 3);
    dbw_ue(b, 0); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 1); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 1); dbw_se(b, 0); dbw_se(b, 1); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_ue(b, 6); dbw_ue(b, 4); dbw_ue(b, 0);
    dbw_se(b, 0); dbw_ue(b, 1);

    DMV4 *g = v->grid_l0;
    const uint8_t *bzu8 = v->active_job->base_zu8;
    for (int mby = 0; mby < DMBH; mby++) {
        for (int mbx = 0; mbx < DMBW; mbx++) {
            dbw_ue(b, 0);
            int bx0 = mbx * 4, by0 = mby * 4;
            int ty0 = (by0 < DTH) ? by0 : (DTH - 1);
            uint8_t z0 = bzu8[ty0 * DTW + bx0];
            int uni = 1;
            for (int dy = 0; dy < 4 && uni; dy++) {
                int ty = by0 + dy; if (ty >= DTH) ty = DTH - 1;
                for (int dx = 0; dx < 4; dx++) if (bzu8[ty * DTW + bx0 + dx] != z0) { uni = 0; break; }
            }
            if (uni) {
                int mx, my; dvpu_zswatch_mv(bx0, by0, z0, &mx, &my);
                int px, py; doom_mvp(g, DTW, bx0, by0, 4, 0, &px, &py);
                dbw_ue(b, 0); dbw_se(b, mx - px); dbw_se(b, my - py); dbw_ue(b, 0);
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++) g[(by0+dy)*DTW + bx0+dx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
            } else {
                dbw_ue(b, 3);
                for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, 3);
                for (int p8 = 0; p8 < 4; p8++) {
                    int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                    for (int p4 = 0; p4 < 4; p4++) {
                        int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                        int ty = (by < DTH) ? by : (DTH - 1);
                        int mx, my; dvpu_zswatch_mv(bx, by, bzu8[ty * DTW + bx], &mx, &my);
                        int px, py; doom_mvp(g, DTW, bx, by, 1, 0, &px, &py);
                        dbw_se(b, mx - px); dbw_se(b, my - py);
                        g[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
                    }
                }
                dbw_ue(b, 0);
            }
        }
    }
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 0);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
}

/* ============================================================================
 * 2. 1-Slice B_8x8(B_L0_4x4 / B_Bi_4x4) 1x1-Pixel Edge-Stencil Mask -> R14
 * ============================================================================ */
static uint32_t dvpu_emit_ov_stencil(DoomNvdecVPU *v, int ov_layer, double *cs, double *ds, uint32_t *ops) {
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    dbw_ue(b, 0); dbw_ue(b, 6); dbw_ue(b, 0);
    dbw_bits(b, v->seq & 255u, 8); dbw_bits(b, (v->seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_bits(b, 1, 1); dbw_ue(b, 0); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, 0); dbw_ue(b, 3);
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, 0); dbw_ue(b, 3);
    dbw_ue(b, 0); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 2); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 2); dbw_se(b, 0); dbw_se(b, 2); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 2); dbw_se(b, -1);
    dbw_bits(b, 1, 1); dbw_se(b, 2); dbw_se(b, -1); dbw_se(b, 2); dbw_se(b, -1);
    dbw_bits(b, 1, 1); dbw_ue(b, 6); dbw_ue(b, 14); dbw_ue(b, 0);
    dbw_se(b, 0); dbw_ue(b, 1);

    DMV4 *g0 = v->grid_l0, *g1 = v->grid_l1;
    const uint8_t *ov_cnt = v->active_job->ov_cnt;
    const OvSlot *ov_slots = v->active_job->ov_slots;
    uint32_t edge_mbs = 0;
    int skip_run = 0;

    for (int mby = 0; mby < DMBH; mby++) {
        if (mby >= 56) { skip_run += DMBW; continue; }
        for (int mbx = 0; mbx < DMBW; mbx++) {
            int bx0 = mbx * 4, by0 = mby * 4;
            int any_act = 0;
            for (int dy = 0; dy < 4 && !any_act; dy++) {
                int ty = by0 + dy; if (ty >= DTH) continue;
                int ro = ty * DTW + bx0;
                for (int dx = 0; dx < 4; dx++) if (ov_cnt[ro + dx] > ov_layer) { any_act = 1; break; }
            }
            if (!any_act) {
                dbw_ue(b, (uint32_t)skip_run); skip_run = 0;
                int mx, my; dvpu_stencil_mv(bx0, by0, 0xFFFEu, &mx, &my);
                if (mbx > 0 && mbx < DMBW - 1 && mby > 0 && mby != 32 &&
                    g0[by0 * DTW + bx0 - 1].x == mx + 64 && g0[by0 * DTW + bx0 - 1].y == my &&
                    g0[(by0 - 1) * DTW + bx0].x == mx && g0[(by0 - 1) * DTW + bx0].y == my + 64 &&
                    g0[(by0 - 1) * DTW + bx0 + 4].x == mx - 64 && g0[(by0 - 1) * DTW + bx0 + 4].y == my + 64) {
                    dbw_ue(b, 1); dbw_se(b, 0); dbw_se(b, -64); dbw_ue(b, 0);
                } else {
                    int px, py; doom_mvp(g0, DTW, bx0, by0, 4, 0, &px, &py);
                    dbw_ue(b, 1); dbw_se(b, mx - px); dbw_se(b, my - py); dbw_ue(b, 0);
                }
                DMV4 v0 = {(int16_t)mx, (int16_t)my, 0}, vn = {0, 0, -1};
                for (int dy = 0; dy < 4; dy++) {
                    int row = (by0 + dy) * DTW + bx0;
                    g0[row]=v0; g0[row+1]=v0; g0[row+2]=v0; g0[row+3]=v0;
                    g1[row]=vn; g1[row+1]=vn; g1[row+2]=vn; g1[row+3]=vn;
                }
                continue;
            }
            dbw_ue(b, (uint32_t)skip_run); skip_run = 0;
            edge_mbs++;
            int st[4];
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int ha = 0, hb = 0;
                for (int dy = 0; dy < 2; dy++) {
                    int ty = by0 + oy + dy; if (ty >= DTH) continue;
                    for (int dx = 0; dx < 2; dx++) {
                        int idx = ty * DTW + bx0 + ox + dx;
                        if (ov_cnt[idx] > ov_layer) {
                            ha = 1;
                            if (ov_slots[idx * MAX_OV_SLOTS + ov_layer].st1 != 0xFFFFu) hb = 1;
                        }
                    }
                }
                st[p8] = !ha ? 1 : (hb ? 12 : 10);
            }
            dbw_ue(b, 22);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)st[p8]);
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                if (st[p8] == 1) {
                    int bx = bx0 + ox, by = by0 + oy;
                    int mx, my; dvpu_stencil_mv(bx, by, 0xFFFEu, &mx, &my);
                    int px, py; doom_mvp(g0, DTW, bx, by, 2, 0, &px, &py);
                    dbw_se(b, mx - px); dbw_se(b, my - py);
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) g0[(by+dy)*DTW + bx+dx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
                } else {
                    for (int p4 = 0; p4 < 4; p4++) {
                        int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                        uint16_t s0 = 0xFFFEu;
                        if (by < DTH) {
                            int idx = by * DTW + bx;
                            if (ov_cnt[idx] > ov_layer) s0 = ov_slots[idx * MAX_OV_SLOTS + ov_layer].st0;
                        }
                        int mx, my; dvpu_stencil_mv(bx, by, s0, &mx, &my);
                        int px, py; doom_mvp(g0, DTW, bx, by, 1, 0, &px, &py);
                        dbw_se(b, mx - px); dbw_se(b, my - py);
                        g0[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
                    }
                }
            }
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                if (st[p8] != 12) {
                    int bx = bx0 + ox, by = by0 + oy;
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) g1[(by+dy)*DTW + bx+dx] = (DMV4){0, 0, -1};
                } else {
                    for (int p4 = 0; p4 < 4; p4++) {
                        int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                        uint16_t s1 = 0xFFFEu;
                        if (by < DTH) {
                            int idx = by * DTW + bx;
                            if (ov_cnt[idx] > ov_layer) s1 = ov_slots[idx * MAX_OV_SLOTS + ov_layer].st1;
                        }
                        int mx, my; dvpu_stencil_mv(bx, by, s1, &mx, &my);
                        int px, py; doom_mvp(g1, DTW, bx, by, 1, 0, &px, &py);
                        dbw_se(b, mx - px); dbw_se(b, my - py);
                        g1[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
                    }
                }
            }
            dbw_ue(b, 0);
        }
    }
    if (skip_run > 0) dbw_ue(b, (uint32_t)skip_run);
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 0);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
    return edge_mbs;
}

/* ============================================================================
 * 3. Overlay Textures -> R11 (with P_SKIP on all empty MBs = 5x smaller/faster!)
 * ============================================================================ */
static void dvpu_emit_ov_tex(DoomNvdecVPU *v, int ov_layer, double *cs, double *ds, uint32_t *ops) {
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    emit_doom_world_wp_hdr(b, 11, v->seq);
    DMV4 *g = v->grid_l0;
    const uint8_t *ov_cnt = v->active_job->ov_cnt;
    const OvSlot *ov_slots = v->active_job->ov_slots;
    int skip_run = 0;

    for (int mby = 0; mby < DMBH; mby++) {
        for (int mbx = 0; mbx < DMBW; mbx++) {
            int bx0 = mbx * 4, by0 = mby * 4;
            int any_act = 0;
            if (mby < 56) {
                for (int dy = 0; dy < 4 && !any_act; dy++) {
                    int ty = by0 + dy; if (ty >= DTH) continue;
                    int ro = ty * DTW + bx0;
                    for (int dx = 0; dx < 4; dx++) if (ov_cnt[ro + dx] > ov_layer) { any_act = 1; break; }
                }
            }
            if (!any_act) {
                /* P_SKIP! Masked out by R14=255 -> 0 bits emitted, zero doom_mvp overhead! */
                skip_run++;
                int sx = 0, sy = 0;
                if (bx0 > 0 && by0 > 0) {
                    DMV4 mA = g[by0 * DTW + bx0 - 1], mB = g[(by0 - 1) * DTW + bx0];
                    if (!((mA.ref == 0 && mA.x == 0 && mA.y == 0) || (mB.ref == 0 && mB.x == 0 && mB.y == 0)))
                        doom_mvp(g, DTW, bx0, by0, 4, 0, &sx, &sy);
                }
                DMV4 sv = {(int16_t)sx, (int16_t)sy, 0};
                for (int dy = 0; dy < 4; dy++) {
                    int row = (by0 + dy) * DTW + bx0;
                    g[row]=sv; g[row+1]=sv; g[row+2]=sv; g[row+3]=sv;
                }
                continue;
            }
            dbw_ue(b, (uint32_t)skip_run); skip_run = 0;

            int8_t r8[4]; int sub8[4];
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int ha = 0; int8_t ref = 0;
                for (int dy = 0; dy < 2; dy++) {
                    int ty = by0 + oy + dy; if (ty >= DTH) continue;
                    for (int dx = 0; dx < 2; dx++) {
                        int idx = ty * DTW + bx0 + ox + dx;
                        if (ov_cnt[idx] > ov_layer) {
                            ref = (int8_t)ov_slots[idx * MAX_OV_SLOTS + ov_layer].ref_idx;
                            ha = 1;
                        }
                    }
                }
                r8[p8] = ref; sub8[p8] = ha ? 3 : 0;
            }
            dbw_ue(b, 3);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)sub8[p8]);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)r8[p8]);
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int8_t ref = r8[p8];
                if (sub8[p8] == 0) {
                    int bx = bx0 + ox, by = by0 + oy;
                    int px, py; doom_mvp(g, DTW, bx, by, 2, ref, &px, &py);
                    dbw_se(b, 0 - px); dbw_se(b, 0 - py);
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) g[(by+dy)*DTW + bx+dx] = (DMV4){0, 0, ref};
                } else {
                    for (int p4 = 0; p4 < 4; p4++) {
                        int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                        int mx = 0, my = 0;
                        if (by < DTH) {
                            int idx = by * DTW + bx;
                            if (ov_cnt[idx] > ov_layer) {
                                const OvSlot *oe = &ov_slots[idx * MAX_OV_SLOTS + ov_layer];
                                dvpu_tile_mv(bx, by, oe->ax_q, oe->ay_q, &mx, &my);
                            }
                        }
                        int px, py; doom_mvp(g, DTW, bx, by, 1, ref, &px, &py);
                        dbw_se(b, mx - px); dbw_se(b, my - py);
                        g[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, ref};
                    }
                }
            }
            dbw_ue(b, 0);
        }
    }
    if (skip_run > 0) dbw_ue(b, (uint32_t)skip_run);
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 0);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
}

static void dvpu_emit_ov_zlayer(DoomNvdecVPU *v, int ov_layer, double *cs, double *ds, uint32_t *ops) {
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    dbw_ue(b, 0); dbw_ue(b, 5); dbw_ue(b, 0);
    dbw_bits(b, v->seq & 255u, 8); dbw_bits(b, (v->seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, 0); dbw_ue(b, 3);
    dbw_ue(b, 0); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 1); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 1); dbw_se(b, 0); dbw_se(b, 1); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_ue(b, 6); dbw_ue(b, 11); dbw_ue(b, 0);
    dbw_se(b, 0); dbw_ue(b, 1);

    DMV4 *g = v->grid_l0;
    const uint8_t *ov_cnt = v->active_job->ov_cnt;
    const OvSlot *ov_slots = v->active_job->ov_slots;
    int skip_run = 0;
    for (int mby = 0; mby < DMBH; mby++) {
        for (int mbx = 0; mbx < DMBW; mbx++) {
            int bx0 = mbx * 4, by0 = mby * 4;
            int any_act = 0;
            for (int dy = 0; dy < 4 && !any_act; dy++) {
                int ty = by0 + dy; if (ty >= DTH) continue;
                for (int dx = 0; dx < 4; dx++) if (ov_cnt[ty * DTW + bx0 + dx] > ov_layer) { any_act = 1; break; }
            }
            if (!any_act) {
                skip_run++;
                int sx = 0, sy = 0;
                if (bx0 > 0 && by0 > 0) doom_mvp(g, DTW, bx0, by0, 4, 0, &sx, &sy);
                DMV4 sv = {(int16_t)sx, (int16_t)sy, 0};
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++) g[(by0+dy)*DTW + bx0+dx] = sv;
                continue;
            }
            dbw_ue(b, (uint32_t)skip_run); skip_run = 0;
            dbw_ue(b, 3);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, 3);
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                for (int p4 = 0; p4 < 4; p4++) {
                    int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                    uint8_t zu8 = 255;
                    if (by < DTH) {
                        int idx = by * DTW + bx;
                        if (ov_cnt[idx] > ov_layer) zu8 = ov_slots[idx * MAX_OV_SLOTS + ov_layer].z_u8;
                    }
                    int mx, my; dvpu_zswatch_mv(bx, by, zu8, &mx, &my);
                    int px, py; doom_mvp(g, DTW, bx, by, 1, 0, &px, &py);
                    dbw_se(b, mx - px); dbw_se(b, my - py);
                    g[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
                }
            }
            dbw_ue(b, 0);
        }
    }
    if (skip_run > 0) dbw_ue(b, (uint32_t)skip_run);
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 0);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
}

/* ============================================================================
 * 4. 100% Hardware 1x1-Pixel Alpha-Cutout DOOM Sprites + Weapon (R8 + R9)
 * ============================================================================ */
static void dvpu_emit_spr_mask(DoomNvdecVPU *v, const SprTile *st, double *cs, double *ds, uint32_t *ops) {
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    dbw_ue(b, 0); dbw_ue(b, 5); dbw_ue(b, 0);
    dbw_bits(b, v->seq & 255u, 8); dbw_bits(b, (v->seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_ue(b, 0); /* L0[0] = R9 (LT_SPR_MSK) */
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, 9); dbw_ue(b, 3);
    dbw_ue(b, 0); dbw_ue(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 1); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 1); dbw_se(b, 0); dbw_se(b, 1); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_ue(b, 6); dbw_ue(b, 14); dbw_ue(b, 0); /* -> R14 SCRATCH_MASK */
    dbw_se(b, 0); dbw_ue(b, 1);

    DMV4 *g = v->grid_l0;
    int skip_run = 0;
    for (int mby = 0; mby < DMBH; mby++) {
        if (mby >= 56) { skip_run += DMBW; continue; }
        for (int mbx = 0; mbx < DMBW; mbx++) {
            int bx0 = mbx * 4, by0 = mby * 4;
            int any = 0;
            for (int dy = 0; dy < 4 && !any; dy++) {
                int ty = by0 + dy; if (ty >= DTH) continue;
                int ro = ty * DTW + bx0;
                for (int dx = 0; dx < 4; dx++) if (st[ro + dx].active) { any = 1; break; }
            }
            if (!any) {
                dbw_ue(b, (uint32_t)skip_run); skip_run = 0;
                int mx, my; dvpu_tile_mv(bx0, by0, SPR_OUT_X * 4, SPR_OUT_Y * 4, &mx, &my);
                if (mbx > 0 && mbx < DMBW - 1 && mby > 0 && mby != 32 &&
                    g[by0 * DTW + bx0 - 1].x == mx + 64 && g[by0 * DTW + bx0 - 1].y == my &&
                    g[(by0 - 1) * DTW + bx0].x == mx && g[(by0 - 1) * DTW + bx0].y == my + 64 &&
                    g[(by0 - 1) * DTW + bx0 + 4].x == mx - 64 && g[(by0 - 1) * DTW + bx0 + 4].y == my + 64) {
                    dbw_ue(b, 0); dbw_se(b, 0); dbw_se(b, -64); dbw_ue(b, 0);
                } else {
                    int px, py; doom_mvp(g, DTW, bx0, by0, 4, 0, &px, &py);
                    dbw_ue(b, 0); dbw_se(b, mx - px); dbw_se(b, my - py); dbw_ue(b, 0);
                }
                DMV4 sv = {(int16_t)mx, (int16_t)my, 0};
                for (int dy = 0; dy < 4; dy++) {
                    int row = (by0 + dy) * DTW + bx0;
                    g[row]=sv; g[row+1]=sv; g[row+2]=sv; g[row+3]=sv;
                }
                continue;
            }
            dbw_ue(b, (uint32_t)skip_run); skip_run = 0;
            int sub8[4];
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int ha = 0;
                for (int dy = 0; dy < 2 && !ha; dy++) {
                    int ty = by0 + oy + dy; if (ty >= DTH) continue;
                    for (int dx = 0; dx < 2; dx++) if (st[ty * DTW + bx0 + ox + dx].active) { ha = 1; break; }
                }
                sub8[p8] = ha ? 3 : 0;
            }
            dbw_ue(b, 3);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)sub8[p8]);
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                if (sub8[p8] == 0) {
                    int bx = bx0 + ox, by = by0 + oy;
                    int mx, my; dvpu_tile_mv(bx, by, SPR_OUT_X * 4, SPR_OUT_Y * 4, &mx, &my);
                    int px, py; doom_mvp(g, DTW, bx, by, 2, 0, &px, &py);
                    dbw_se(b, mx - px); dbw_se(b, my - py);
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) g[(by+dy)*DTW + bx+dx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
                } else {
                    for (int p4 = 0; p4 < 4; p4++) {
                        int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                        int ax = SPR_OUT_X * 4, ay = SPR_OUT_Y * 4;
                        if (by < DTH) {
                            const SprTile *t = &st[by * DTW + bx];
                            if (t->active) { ax = t->ax_q; ay = t->ay_q; }
                        }
                        /* Integer-pel mask fetch keeps R14 strictly {0, 255} binary! */
                        int mx, my; dvpu_tile_mv(bx, by, ax & ~3, ay & ~3, &mx, &my);
                        int px, py; doom_mvp(g, DTW, bx, by, 1, 0, &px, &py);
                        dbw_se(b, mx - px); dbw_se(b, my - py);
                        g[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, 0};
                    }
                }
            }
            dbw_ue(b, 0);
        }
    }
    if (skip_run > 0) dbw_ue(b, (uint32_t)skip_run);
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 0);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
}

static void dvpu_emit_spr_rgb(DoomNvdecVPU *v, const SprTile *st, double *cs, double *ds, uint32_t *ops) {
    static const int lum_w[5] = { 22, 34, 46, 56, 64 };
    static const int chr_w[5] = { 34, 42, 50, 58, 64 };
    double t0 = vpu_now_s();
    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    dbw_ue(b, 0); dbw_ue(b, 5); dbw_ue(b, 0);
    dbw_bits(b, v->seq & 255u, 8); dbw_bits(b, (v->seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_ue(b, 4); /* 5 L0 light slots all -> R8 (LT_SPR_RGB) */
    dbw_bits(b, 1, 1);
    for (int s = 0; s < 5; s++) { dbw_ue(b, 2); dbw_ue(b, 8); }
    dbw_ue(b, 3);
    dbw_ue(b, 6); dbw_ue(b, 6);
    for (int s = 0; s < 5; s++) {
        int co = 128 - 2 * chr_w[s];
        dbw_bits(b, 1, 1); dbw_se(b, lum_w[s]); dbw_se(b, 0);
        dbw_bits(b, 1, 1); dbw_se(b, chr_w[s]); dbw_se(b, co); dbw_se(b, chr_w[s]); dbw_se(b, co);
    }
    dbw_bits(b, 1, 1); dbw_ue(b, 6); dbw_ue(b, 11); dbw_ue(b, 0); /* -> R11 */
    dbw_se(b, 0); dbw_ue(b, 1);

    DMV4 *g = v->grid_l0;
    int skip_run = 0;
    for (int mby = 0; mby < DMBH; mby++) {
        for (int mbx = 0; mbx < DMBW; mbx++) {
            int bx0 = mbx * 4, by0 = mby * 4;
            int any = 0;
            if (mby < 56) {
                for (int dy = 0; dy < 4 && !any; dy++) {
                    int ty = by0 + dy; if (ty >= DTH) continue;
                    int ro = ty * DTW + bx0;
                    for (int dx = 0; dx < 4; dx++) if (st[ro + dx].active) { any = 1; break; }
                }
            }
            if (!any) {
                skip_run++;
                int sx = 0, sy = 0;
                if (bx0 > 0 && by0 > 0) doom_mvp(g, DTW, bx0, by0, 4, 0, &sx, &sy);
                DMV4 sv = {(int16_t)sx, (int16_t)sy, 0};
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++) g[(by0+dy)*DTW + bx0+dx] = sv;
                continue;
            }
            dbw_ue(b, (uint32_t)skip_run); skip_run = 0;
            int8_t r8[4]; int sub8[4];
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int ha = 0; int8_t ref = 4;
                for (int dy = 0; dy < 2; dy++) {
                    int ty = by0 + oy + dy; if (ty >= DTH) continue;
                    for (int dx = 0; dx < 2; dx++) {
                        const SprTile *t = &st[ty * DTW + bx0 + ox + dx];
                        if (t->active) { ha = 1; ref = (int8_t)(t->light_lvl < 5 ? t->light_lvl : 4); }
                    }
                }
                r8[p8] = ref; sub8[p8] = ha ? 3 : 0;
            }
            dbw_ue(b, 3);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)sub8[p8]);
            for (int p8 = 0; p8 < 4; p8++) dbw_ue(b, (uint32_t)r8[p8]);
            for (int p8 = 0; p8 < 4; p8++) {
                int ox = (p8 & 1) * 2, oy = (p8 >> 1) * 2;
                int8_t ref = r8[p8];
                if (sub8[p8] == 0) {
                    int bx = bx0 + ox, by = by0 + oy;
                    int px, py; doom_mvp(g, DTW, bx, by, 2, ref, &px, &py);
                    dbw_se(b, 0 - px); dbw_se(b, 0 - py);
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) g[(by+dy)*DTW + bx+dx] = (DMV4){0, 0, ref};
                } else {
                    for (int p4 = 0; p4 < 4; p4++) {
                        int bx = bx0 + ox + (p4 & 1), by = by0 + oy + (p4 >> 1);
                        int mx = 0, my = 0;
                        if (by < DTH) {
                            const SprTile *t = &st[by * DTW + bx];
                            if (t->active) dvpu_tile_mv(bx, by, t->ax_q & ~3, t->ay_q & ~3, &mx, &my);
                        }
                        int px, py; doom_mvp(g, DTW, bx, by, 1, ref, &px, &py);
                        dbw_se(b, mx - px); dbw_se(b, my - py);
                        g[by * DTW + bx] = (DMV4){(int16_t)mx, (int16_t)my, ref};
                    }
                }
            }
            dbw_ue(b, 0);
        }
    }
    if (skip_run > 0) dbw_ue(b, (uint32_t)skip_run);
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x61, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 0);
    double t2 = vpu_now_s();
    v->seq++; (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
}

/* ============================================================================
 * 5. Final HUD + Genuine DOOM.WAD STBAR + Digits + Doomguy Face + Pain Flash!
 * ============================================================================ */
static void place_hud_text(HudMb *mbs, int col, int row, const char *s) {
    if (row < 0 || row >= DMBH) return;
    for (int i = 0; s[i] && (col + i) < DMBW; i++) {
        int ch = (unsigned char)s[i];
        if (ch < 32 || ch > 127) ch = 32;
        ch -= 32;
        HudMb *m = &mbs[row * DMBW + col + i];
        m->mode = 1;
        m->ax_q = (int16_t)((HUD_FONT_X + (ch % 16) * 16) * 4);
        m->ay_q = (int16_t)((HUD_FONT_Y + (ch / 16) * 16) * 4);
    }
}

static void place_stbar_num(HudMb *mbs, int right_mbx, int top_mby, int val, int show_pct) {
    char buf[16];
    if (val < 0) val = 0;
    if (val > 999) val = 999;
    if (show_pct) snprintf(buf, sizeof(buf), "%d%%", val);
    else          snprintf(buf, sizeof(buf), "%d", val);
    int len = (int)strlen(buf);
    int start_x = right_mbx - len * 4;
    for (int i = 0; i < len; i++) {
        int di = (buf[i] == '%') ? 10 : ((buf[i] == '-') ? 11 : (buf[i] - '0'));
        if (di < 0 || di > 11) continue;
        for (int dy = 0; dy < 5; dy++) {
            for (int dx = 0; dx < 4; dx++) {
                int mx = start_x + i * 4 + dx, my = top_mby + dy;
                if (mx < 0 || mx >= DMBW || my < 0 || my >= DMBH) continue;
                HudMb *m = &mbs[my * DMBW + mx];
                m->mode = 1;
                m->ax_q = (int16_t)((di * 64 + dx * 16) * 4);
                m->ay_q = (int16_t)((HUD_NUM_Y + dy * 16) * 4);
            }
        }
    }
}

static void dvpu_emit_final_hud(DoomNvdecVPU *v, const DoomHudState *hud, int src_reg,
                                double *cs, double *ds, uint32_t *ops) {
    double t0 = vpu_now_s();
    HudMb *mbs = v->hud_mbs;
    memset(mbs, 0, (size_t)DNMBS * sizeof(HudMb));

    /* 1. Bottom 12 MB rows (y=888..1079 -> mby=56..67): Genuine 6x DOOM.WAD STBAR! */
    for (int mby = 56; mby < DMBH; mby++) {
        int sy = (mby - 56) * 16;
        if (sy > 176) sy = 176;
        for (int mbx = 0; mbx < DMBW; mbx++) {
            HudMb *m = &mbs[mby * DMBW + mbx];
            m->mode = 1;
            m->ax_q = (int16_t)(mbx * 16 * 4);
            m->ay_q = (int16_t)((HUD_STBAR_Y + sy) * 4);
        }
    }

    if (hud) {
        /* Live Ammo (left), Health % (mid-left), Doomguy Mugshot (center), Armor % (mid-right), Keycards! */
        place_stbar_num(mbs, 16, 57, hud->ammo, 0);
        place_stbar_num(mbs, 38, 57, hud->health, 1);
        place_stbar_num(mbs, 87, 57, hud->armor, 1);

        int fidx = (hud->health <= 0) ? 5 : ((hud->health < 20) ? 4 : ((hud->health < 40) ? 3 :
                   ((hud->health < 60) ? 2 : ((hud->health < 80) ? 1 : 0))));
        for (int dy = 0; dy < 11; dy++)
            for (int dx = 0; dx < 9; dx++) {
                int mx = 55 + dx, my = 56 + dy;
                if (my < DMBH) {
                    HudMb *m = &mbs[my * DMBW + mx];
                    m->mode = 1;
                    m->ax_q = (int16_t)((768 + fidx * 144 + dx * 16) * 4);
                    m->ay_q = (int16_t)((HUD_FACE_Y + dy * 16) * 4);
                }
            }
        for (int k = 0; k < 3; k++) {
            if (!hud->has_key[k]) continue;
            int kx = 90, ky = 57 + k * 3;
            for (int dy = 0; dy < 3; dy++)
                for (int dx = 0; dx < 3; dx++) {
                    if (ky + dy < DMBH) {
                        HudMb *m = &mbs[(ky + dy) * DMBW + kx + dx];
                        m->mode = 1;
                        m->ax_q = (int16_t)((k * 48 + dx * 16) * 4);
                        m->ay_q = (int16_t)((HUD_KEY_Y + dy * 16) * 4);
                    }
                }
        }

        /* Crisp green crosshair at viewport center (mbx=60, mby=28) */
        mbs[28 * DMBW + 60].mode = 1;
        mbs[28 * DMBW + 60].ax_q = (int16_t)(HUD_XHAIR_X * 4);
        mbs[28 * DMBW + 60].ay_q = (int16_t)(HUD_XHAIR_Y * 4);

        /* Top 3-row Telemetry Banner + status message */
        if (hud->show_hud) {
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < DMBW; c++) {
                    mbs[r * DMBW + c].mode = 2;
                    mbs[r * DMBW + c].ax_q = 0;
                    mbs[r * DMBW + c].ay_q = (int16_t)(SKY_SWATCH_Y * 4);
                }
            place_hud_text(mbs, 0, 0, hud->hud_line0);
            place_hud_text(mbs, 0, 1, hud->hud_line1);
            place_hud_text(mbs, 0, 2, hud->hud_line2);
            if (hud->msg[0]) place_hud_text(mbs, 2, 4, hud->msg);
        }
    }

    DBW *b = &v->bw; b->len = 0; b->bb = 0; b->bc = 0;
    dbw_ue(b, 0); dbw_ue(b, 6); dbw_ue(b, 0);
    dbw_bits(b, v->seq & 255u, 8); dbw_bits(b, (v->seq * 2u) & 255u, 8);
    dbw_bits(b, 1, 1); dbw_bits(b, 1, 1); dbw_ue(b, 0); dbw_ue(b, 1); /* L0[0]=src_reg, L1[0]=R10 HUD, L1[1]=R15 dark */
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, (uint32_t)src_reg); dbw_ue(b, 3);
    dbw_bits(b, 1, 1); dbw_ue(b, 2); dbw_ue(b, 10); dbw_ue(b, 2); dbw_ue(b, 15); dbw_ue(b, 3);
    dbw_ue(b, 5); dbw_ue(b, 5);

    /* L0[0]: Hardware WP Pain Flash (red Cr boost!) or Bonus Flash (gold boost!) or Z-Buf grayscale! */
    int oY = 0, oCb = 0, oCr = 0;
    if (hud && src_reg == 5) {
        if (hud->pain_flash > 0.02f) {
            oCr = (int)(hud->pain_flash * 52.0f);
            oCb = -(int)(hud->pain_flash * 22.0f);
        } else if (hud->bonus_flash > 0.02f) {
            oY  = (int)(hud->bonus_flash * 24.0f);
            oCb = -(int)(hud->bonus_flash * 16.0f);
            oCr = (int)(hud->bonus_flash * 10.0f);
        }
    }
    dbw_bits(b, 1, 1); dbw_se(b, 32); dbw_se(b, oY);
    if (src_reg == 4) {
        dbw_bits(b, 1, 1); dbw_se(b, 0); dbw_se(b, 127); dbw_se(b, 0); dbw_se(b, 127);
    } else {
        dbw_bits(b, 1, 1); dbw_se(b, 32); dbw_se(b, oCb); dbw_se(b, 32); dbw_se(b, oCr);
    }
    /* L1[0]: R10 opaque STBAR/digits/face/font */
    dbw_bits(b, 1, 1); dbw_se(b, 32); dbw_se(b, 0);
    dbw_bits(b, 1, 1); dbw_se(b, 32); dbw_se(b, 0); dbw_se(b, 32); dbw_se(b, 0);
    /* L1[1]: R15 translucent dark banner */
    dbw_bits(b, 1, 1); dbw_se(b, 32); dbw_se(b, -28);
    dbw_bits(b, 1, 1); dbw_se(b, 32); dbw_se(b, 0); dbw_se(b, 32); dbw_se(b, 0);
    dbw_se(b, 0); dbw_ue(b, 1);

    DMV4 *g0 = v->grid_l0, *g1 = v->grid_l1;
    for (int mby = 0; mby < DMBH; mby++) {
        for (int mbx = 0; mbx < DMBW; mbx++) {
            dbw_ue(b, 0);
            int bx0 = mbx * 4, by0 = mby * 4;
            const HudMb *hm = &mbs[mby * DMBW + mbx];
            if (hm->mode == 1) {
                int mx, my; dvpu_tile_mv(bx0, by0, hm->ax_q, hm->ay_q, &mx, &my);
                int px, py; doom_mvp(g1, DTW, bx0, by0, 4, 0, &px, &py);
                dbw_ue(b, 2); dbw_ue(b, 0); /* B_L1_16x16, L1[0]=R10 */
                dbw_se(b, mx - px); dbw_se(b, my - py); dbw_ue(b, 0);
                DMV4 v1 = {(int16_t)mx, (int16_t)my, 0}, vn = {0, 0, -1};
                for (int dy = 0; dy < 4; dy++) {
                    int row = (by0 + dy) * DTW + bx0;
                    g0[row]=vn; g0[row+1]=vn; g0[row+2]=vn; g0[row+3]=vn;
                    g1[row]=v1; g1[row+1]=v1; g1[row+2]=v1; g1[row+3]=v1;
                }
            } else if (hm->mode == 2) {
                int mx, my; dvpu_tile_mv(bx0, by0, hm->ax_q, hm->ay_q, &mx, &my);
                int p0x, p0y, p1x, p1y;
                doom_mvp(g0, DTW, bx0, by0, 4, 0, &p0x, &p0y);
                doom_mvp(g1, DTW, bx0, by0, 4, 1, &p1x, &p1y);
                dbw_ue(b, 3); dbw_ue(b, 1); /* B_Bi_16x16, L1[1]=R15 dark */
                dbw_se(b, 0 - p0x); dbw_se(b, 0 - p0y);
                dbw_se(b, mx - p1x); dbw_se(b, my - p1y); dbw_ue(b, 0);
                DMV4 v0 = {0, 0, 0}, v1 = {(int16_t)mx, (int16_t)my, 1};
                for (int dy = 0; dy < 4; dy++) {
                    int row = (by0 + dy) * DTW + bx0;
                    g0[row]=v0; g0[row+1]=v0; g0[row+2]=v0; g0[row+3]=v0;
                    g1[row]=v1; g1[row+1]=v1; g1[row+2]=v1; g1[row+3]=v1;
                }
            } else {
                if (mbx > 0 && mby > 0 &&
                    g0[by0 * DTW + bx0 - 1].ref == 0 && g0[by0 * DTW + bx0 - 1].x == 0 && g0[by0 * DTW + bx0 - 1].y == 0 &&
                    g0[(by0 - 1) * DTW + bx0].ref == 0 && g0[(by0 - 1) * DTW + bx0].x == 0 && g0[(by0 - 1) * DTW + bx0].y == 0) {
                    dbw_bits(b, 0x17u, 6); /* EXACT 010_1_1_1 = ue(1) B_L0_16x16, se(0), se(0), ue(0) cbp! */
                } else {
                    int p0x, p0y; doom_mvp(g0, DTW, bx0, by0, 4, 0, &p0x, &p0y);
                    dbw_ue(b, 1);
                    dbw_se(b, 0 - p0x); dbw_se(b, 0 - p0y); dbw_ue(b, 0);
                }
                DMV4 v0 = {0, 0, 0}, vn = {0, 0, -1};
                for (int dy = 0; dy < 4; dy++) {
                    int row = (by0 + dy) * DTW + bx0;
                    g0[row]=v0; g0[row+1]=v0; g0[row+2]=v0; g0[row+3]=v0;
                    g1[row]=vn; g1[row+1]=vn; g1[row+2]=vn; g1[row+3]=vn;
                }
            }
        }
    }
    dbw_trail(b);
    size_t len = 0;
    dbw_append_nal_avx2(&v->nal, &len, &v->nal_cap, 0x01, b->buf, b->len);
    double t1 = vpu_now_s();
    dvpu_submit(v, v->nal, len, 1);
    double t2 = vpu_now_s();
    (*ops)++; *cs += (t1 - t0); *ds += (t2 - t1);
}

/* Worker-thread 1080p NVDEC Execution (runs CONCURRENTLY with Main-Thread 1080p NVENC + AVX2 Bin!) */
static void execute_vpu_job(DoomNvdecVPU *v, int slot) {
    VpuJob *job = &v->jobs[slot];
    v->active_job = job;
    v->cur_out_slot = slot;

    double cavlc_s = 0.0, dec_s = 0.0;
    uint32_t ops = 0, layers_done = 0, max_edge_mbs = 0;

    if (job->show_zbuf) dvpu_emit_base_zbuf(v, &cavlc_s, &dec_s, &ops);
    else                dvpu_emit_base_color(v, &cavlc_s, &dec_s, &ops);
    layers_done = 1;

    for (int L = 0; L < job->max_ov_used; L++) {
        uint32_t embs = dvpu_emit_ov_stencil(v, L, &cavlc_s, &dec_s, &ops);
        if (embs > max_edge_mbs) max_edge_mbs = embs;
        if (job->show_zbuf) {
            dvpu_emit_ov_zlayer(v, L, &cavlc_s, &dec_s, &ops);
            dvpu_add_sat(v, 11, 11, 14, &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v, 12,  4, 11, &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v,  4,  4, 12, &cavlc_s, &dec_s, &ops);
        } else {
            dvpu_emit_ov_tex(v, L, &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v, 12, 11, 14, &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v, 13,  2, 14, &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v,  6,  5, 13, &cavlc_s, &dec_s, &ops);
            dvpu_add_sat(v,  5, 12,  6, &cavlc_s, &dec_s, &ops);
        }
        layers_done++;
    }

    if (!job->show_zbuf) {
        for (int sl = 0; sl < 2; sl++) {
            if (!job->has_spr[sl]) continue;
            dvpu_emit_spr_mask(v, job->spr_layer[sl], &cavlc_s, &dec_s, &ops);
            dvpu_emit_spr_rgb(v, job->spr_layer[sl], &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v, 12, 11, 14, &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v, 13,  2, 14, &cavlc_s, &dec_s, &ops);
            dvpu_sub_sat(v,  6,  5, 13, &cavlc_s, &dec_s, &ops);
            dvpu_add_sat(v,  5, 12,  6, &cavlc_s, &dec_s, &ops);
            layers_done++;
        }
    }

    dvpu_emit_final_hud(v, &job->hud, job->show_zbuf ? 4 : 5, &cavlc_s, &dec_s, &ops);

    job->cavlc_ms     = cavlc_s * 1e3;
    job->nvdec_ms     = dec_s * 1e3;
    job->nvdec_ops    = ops;
    job->layers_exec  = layers_done;
    job->max_edge_mbs = max_edge_mbs;
}

/* ============================================================================
 * Main Double-Buffered NVDOOM-1080p Entry: AVX2 Bin (Main) || 1080p NVDEC (Worker)!
 * ============================================================================ */
void doom_vpu_render_frame(DoomNvdecVPU *v,
                           const DoomPrim *prims, uint32_t n_prims,
                           const DoomSpriteInst *sprites, uint32_t n_sprites,
                           const DoomHudState *hud,
                           int vpu_1x1_mode, int max_ov_layers, int show_zbuf,
                           uint8_t **out_y, uint8_t **out_uv,
                           DoomStats *stats) {
    if (!v || !v->level_uploaded) return;
    if (max_ov_layers < 1) max_ov_layers = 1;
    if (max_ov_layers > MAX_OV_SLOTS) max_ov_layers = MAX_OV_SLOTS;
    if (!vpu_1x1_mode) max_ov_layers = 0;

    int cur = v->next_slot;
    VpuJob *job = &v->jobs[cur];
    BaseTile *base_tile = job->base_tile;
    uint8_t  *base_zu8  = job->base_zu8;
    uint8_t  *ov_cnt    = job->ov_cnt;
    OvSlot   *ov_slots  = job->ov_slots;

    /* 1. AVX2+FMA3 Coarse 4x4 Tile Binning into job[cur] WHILE NVDEC worker finishes job[prev]! */
    double tb0 = vpu_now_s();
    const __m256 vfar = _mm256_set1_ps(1e30f);
    for (int i = 0; i < 224 * DTW; i += 8) {
        _mm256_storeu_ps(v->int_z + i, vfar);
        _mm256_storeu_ps(v->ctr_z + i, vfar);
    }
    memset(base_zu8,    255, (size_t)224 * DTW);
    memset(v->ctr_zu8,  255, (size_t)224 * DTW);
    memset(ov_cnt,      0,   (size_t)224 * DTW);
    memset(v->seam_cnt, 0,   (size_t)224 * DTW);

    const __m256 v_step8 = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    const __m256 v_lim   = _mm256_set1_ps(vpu_1x1_mode ? 2.15f : 0.0f);
    const __m256 v_eps   = _mm256_set1_ps(0.5f);

    for (uint32_t pi = 0; pi < n_prims; pi++) {
        const DoomPrim *pr = &prims[pi];
        int ne = pr->n_edges;
        int tx0 = pr->min_tx, tx1 = pr->max_tx;
        int ty0 = pr->min_ty, ty1 = pr->max_ty;
        if (tx0 < 0) tx0 = 0;
        if (tx1 >= DTW) tx1 = DTW - 1;
        if (ty0 < 0) ty0 = 0;
        if (ty1 >= 224) ty1 = 223;
        if (tx0 > tx1 || ty0 > ty1) continue;

        const AtlasTex *at = (pr->atlas_grp == 0) ? &v->wall_atlas[pr->tex_idx] : &v->flat_atlas[pr->tex_idx];
        uint8_t ref = (uint8_t)(at->reg_slot * 5 + (pr->light_lvl < 5 ? pr->light_lvl : 4));

        float qcx = (float)((tx0 + tx1) * 2 + 2), qcy = (float)((ty0 + ty1) * 2 + 2);
        float dx21 = pr->x2 - pr->x1, dy21 = pr->y2 - pr->y1;
        float dx02 = pr->x0 - pr->x2, dy02 = pr->y0 - pr->y2;
        float invA = pr->invA;
        float qb0 = (dx21 * (qcy - pr->y1) - dy21 * (qcx - pr->x1)) * invA;
        float qb1 = (dx02 * (qcy - pr->y2) - dy02 * (qcx - pr->x2)) * invA;
        float qiw = qb0 * pr->iw0 + qb1 * pr->iw1 + (1.0f - qb0 - qb1) * pr->iw2;
        if (qiw < 1e-5f) qiw = pr->iw0;
        float qzc = 1.0f / qiw;
        float quc = (qb0 * pr->u0w + qb1 * pr->u1w + (1.0f - qb0 - qb1) * pr->u2w) * qzc;
        float qvc = (qb0 * pr->v0w + qb1 * pr->v1w + (1.0f - qb0 - qb1) * pr->v2w) * qzc;
        float qdudx = (pr->duwx - quc * pr->diwx) * qzc, qdudy = (pr->duwy - quc * pr->diwy) * qzc;
        float qdvdx = (pr->dvwx - qvc * pr->diwx) * qzc, qdvdy = (pr->dvwy - qvc * pr->diwy) * qzc;
        float du_px = sqrtf(qdudx * qdudx + qdudy * qdudy);
        float dv_px = sqrtf(qdvdx * qdvdx + qdvdy * qdvdy);
        float tex_px = (du_px * (float)at->mw[0] > dv_px * (float)at->mh[0]) ? (du_px * (float)at->mw[0]) : (dv_px * (float)at->mh[0]);
        int mip = 0;
        if (at->num_mips >= 4 && pr->atlas_grp == 1 && dv_px > du_px * 1.6f && du_px * 32.0f < 1.2f) mip = 3;
        else if (tex_px > 2.8f && at->num_mips >= 3) mip = 2;
        else if (tex_px > 1.4f && at->num_mips >= 2) mip = 1;

        float base_x = (float)at->mx[mip], mr_w = (float)at->mw[mip];
        float base_y = (float)at->my[mip], mr_h = (float)at->mh[mip];

        uint16_t e_ang[4];
        if (vpu_1x1_mode) {
            for (int e = 0; e < ne; e++) {
                float ang = atan2f(pr->eb[e], pr->ea[e]);
                e_ang[e] = (uint16_t)(((int)llroundf(ang * (float)(ST_N_ANG / (2.0 * M_PI)))) & (ST_N_ANG - 1));
            }
        }

        float sx0 = (float)(tx0 * 4) + 1.5f, sy0 = (float)(ty0 * 4) + 1.5f;
        float row_d[4];
        for (int e = 0; e < ne; e++) row_d[e] = pr->ea[e] * sx0 + pr->eb[e] * sy0 + pr->ec[e];
        float row_z = pr->za * sx0 + pr->zb * sy0 + pr->zc;
        float ea4[4], eb4[4];
        for (int e = 0; e < ne; e++) { ea4[e] = pr->ea[e] * 4.0f; eb4[e] = pr->eb[e] * 4.0f; }
        float za4 = pr->za * 4.0f, zb4 = pr->zb * 4.0f;

        float px0 = (float)(tx0 * 4) + 2.0f, py0 = (float)(ty0 * 4) + 2.0f;
        float b0_0 = (dx21 * (py0 - pr->y1) - dy21 * (px0 - pr->x1)) * invA;
        float b1_0 = (dx02 * (py0 - pr->y2) - dy02 * (px0 - pr->x2)) * invA;
        float b2_0 = 1.0f - b0_0 - b1_0;
        float row_iw = b0_0 * pr->iw0 + b1_0 * pr->iw1 + b2_0 * pr->iw2;
        float row_uw = b0_0 * pr->u0w + b1_0 * pr->u1w + b2_0 * pr->u2w;
        float row_vw = b0_0 * pr->v0w + b1_0 * pr->v1w + b2_0 * pr->v2w;
        float diwx4 = pr->diwx * 4.0f, diwy4 = pr->diwy * 4.0f;
        float duwx4 = pr->duwx * 4.0f, duwy4 = pr->duwy * 4.0f;
        float dvwx4 = pr->dvwx * 4.0f, dvwy4 = pr->dvwy * 4.0f;

        __m256 vea0 = _mm256_set1_ps(ea4[0]), vea1 = _mm256_set1_ps(ea4[1]);
        __m256 vea2 = _mm256_set1_ps(ea4[2]), vea3 = _mm256_set1_ps(ne == 4 ? ea4[3] : 0.0f);
        __m256 vza4 = _mm256_set1_ps(za4);

        for (int ty = ty0; ty <= ty1; ty++) {
            float d0 = row_d[0], d1 = row_d[1], d2 = row_d[2], d3 = (ne == 4) ? row_d[3] : -100.0f;
            float zt = row_z;
            float iw_cur = row_iw, uw_cur = row_uw, vw_cur = row_vw;
            int ro = ty * DTW;
            int tx = tx0;

            for (; tx + 7 <= tx1; tx += 8) {
                __m256 vd0 = _mm256_fmadd_ps(v_step8, vea0, _mm256_set1_ps(d0));
                __m256 vd1 = _mm256_fmadd_ps(v_step8, vea1, _mm256_set1_ps(d1));
                __m256 vd2 = _mm256_fmadd_ps(v_step8, vea2, _mm256_set1_ps(d2));
                __m256 vd3 = _mm256_fmadd_ps(v_step8, vea3, _mm256_set1_ps(d3));
                __m256 vz  = _mm256_fmadd_ps(v_step8, vza4, _mm256_set1_ps(zt));
                __m256 vbz = _mm256_loadu_ps(v->int_z + ro + tx);
                __m256 m = _mm256_and_ps(
                    _mm256_and_ps(_mm256_cmp_ps(vd0, v_lim, _CMP_LE_OQ), _mm256_cmp_ps(vd1, v_lim, _CMP_LE_OQ)),
                    _mm256_and_ps(_mm256_cmp_ps(vd2, v_lim, _CMP_LE_OQ), _mm256_cmp_ps(vd3, v_lim, _CMP_LE_OQ)));
                m = _mm256_and_ps(m, _mm256_cmp_ps(vz, _mm256_add_ps(vbz, v_eps), _CMP_LT_OQ));
                int mask = _mm256_movemask_ps(m);
                while (mask) {
                    int bit = __builtin_ctz((unsigned)mask);
                    mask &= mask - 1;
                    float fbit = (float)bit;
                    float ld0 = d0 + ea4[0] * fbit, ld1 = d1 + ea4[1] * fbit;
                    float ld2 = d2 + ea4[2] * fbit, ld3 = d3 + (ne == 4 ? ea4[3] * fbit : 0.0f);
                    float lz = zt + za4 * fbit;
                    int idx = ro + tx + bit;

                    float iw = iw_cur + diwx4 * fbit;
                    if (iw < 1e-5f) iw = qiw;
                    __m128 viw = _mm_set_ss(iw);
                    __m128 r0  = _mm_rcp_ss(viw);
                    float inv_iw = _mm_cvtss_f32(_mm_mul_ss(r0, _mm_fnmadd_ss(viw, r0, _mm_set_ss(2.0f))));
                    float u  = (uw_cur + duwx4 * fbit) * inv_iw;
                    float vv = (vw_cur + dvwx4 * fbit) * inv_iw;
                    float uf = u - floorf(u), vf = vv - floorf(vv);
                    int16_t ax_q = (int16_t)((base_x + uf * mr_w) * 4.0f + 0.5f);
                    int16_t ay_q = (int16_t)((base_y + vf * mr_h) * 4.0f + 0.5f);
                    int zi = (int)(lz + 0.5f);
                    if (zi < 1) zi = 1; else if (zi > 250) zi = 250;

                    if (!vpu_1x1_mode) {
                        if (lz < v->int_z[idx]) {
                            v->int_z[idx] = lz; v->ctr_z[idx] = lz;
                            base_zu8[idx] = (uint8_t)zi;
                            base_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                        }
                    } else if (ld0 <= -2.15f && ld1 <= -2.15f && ld2 <= -2.15f && ld3 <= -2.15f) {
                        if (lz < v->int_z[idx]) {
                            v->int_z[idx] = lz; base_zu8[idx] = (uint8_t)zi;
                            base_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                            if (lz < v->ctr_z[idx]) {
                                v->ctr_z[idx] = lz; v->ctr_zu8[idx] = (uint8_t)zi;
                                v->ctr_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                            }
                            int cnt = ov_cnt[idx];
                            if (cnt > 0) {
                                OvSlot *os = &ov_slots[idx * MAX_OV_SLOTS];
                                int nc = 0;
                                for (int k = 0; k < cnt; k++) if (os[k].z < lz + 0.5f) os[nc++] = os[k];
                                ov_cnt[idx] = (uint8_t)nc;
                            }
                        }
                    } else {
                        if (v->seam_cnt[idx] < 250) v->seam_cnt[idx]++;
                        if (ld0 <= 0.0f && ld1 <= 0.0f && ld2 <= 0.0f && ld3 <= 0.0f && lz < v->ctr_z[idx]) {
                            v->ctr_z[idx] = lz; v->ctr_zu8[idx] = (uint8_t)zi;
                            v->ctr_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                        }
                        float sd[4] = { ld0, ld1, ld2, ld3 };
                        int s_idx[4], sc = 0;
                        for (int e = 0; e < ne; e++) if (sd[e] > -2.15f) s_idx[sc++] = e;
                        if (sc > 2) {
                            for (int a = 0; a < 2; a++) {
                                int best = a;
                                for (int c = a + 1; c < sc; c++) if (sd[s_idx[c]] > sd[s_idx[best]]) best = c;
                                int tmp = s_idx[a]; s_idx[a] = s_idx[best]; s_idx[best] = tmp;
                            }
                            sc = 2;
                        }
                        uint16_t st0 = 0xFFFFu, st1 = 0xFFFFu;
                        if (sc >= 1) {
                            int e = s_idx[0];
                            int db = (int)((sd[e] - 0.08f + 2.4f) * (31.0f / 4.8f) + 0.5f);
                            if (db < 0) db = 0; else if (db > 31) db = 31;
                            st0 = (uint16_t)((e_ang[e] << 5) | (uint16_t)db);
                        }
                        if (sc >= 2) {
                            int e = s_idx[1];
                            int db = (int)((sd[e] - 0.08f + 2.4f) * (31.0f / 4.8f) + 0.5f);
                            if (db < 0) db = 0; else if (db > 31) db = 31;
                            st1 = (uint16_t)((e_ang[e] << 5) | (uint16_t)db);
                        }
                        OvSlot ne_ov = { lz, ax_q, ay_q, st0, st1, ref, (uint8_t)zi };
                        OvSlot *os = &ov_slots[idx * MAX_OV_SLOTS];
                        int cnt = ov_cnt[idx];
                        if (cnt < max_ov_layers) {
                            os[cnt++] = ne_ov;
                            for (int k = cnt - 1; k > 0 && os[k].z > os[k - 1].z; k--) {
                                OvSlot tmp = os[k]; os[k] = os[k - 1]; os[k - 1] = tmp;
                            }
                            ov_cnt[idx] = (uint8_t)cnt;
                        } else if (lz < os[0].z) {
                            os[0] = ne_ov;
                            for (int k = 0; k + 1 < cnt && os[k].z < os[k + 1].z; k++) {
                                OvSlot tmp = os[k]; os[k] = os[k + 1]; os[k + 1] = tmp;
                            }
                        }
                    }
                }
                d0 += ea4[0] * 8.0f; d1 += ea4[1] * 8.0f; d2 += ea4[2] * 8.0f;
                if (ne == 4) d3 += ea4[3] * 8.0f;
                zt += za4 * 8.0f;
                iw_cur += diwx4 * 8.0f; uw_cur += duwx4 * 8.0f; vw_cur += dvwx4 * 8.0f;
            }
            for (; tx <= tx1; tx++) {
                float lim = vpu_1x1_mode ? 2.15f : 0.0f;
                if (d0 <= lim && d1 <= lim && d2 <= lim && d3 <= lim) {
                    int idx = ro + tx;
                    if (zt < v->int_z[idx] + 0.5f) {
                        float iw = (iw_cur < 1e-5f) ? qiw : iw_cur;
                        float inv_iw = 1.0f / iw;
                        float u = uw_cur * inv_iw, vv = vw_cur * inv_iw;
                        float uf = u - floorf(u), vf = vv - floorf(vv);
                        int16_t ax_q = (int16_t)((base_x + uf * mr_w) * 4.0f + 0.5f);
                        int16_t ay_q = (int16_t)((base_y + vf * mr_h) * 4.0f + 0.5f);
                        int zi = (int)(zt + 0.5f);
                        if (zi < 1) zi = 1; else if (zi > 250) zi = 250;

                        if (!vpu_1x1_mode) {
                            if (zt < v->int_z[idx]) {
                                v->int_z[idx] = zt; v->ctr_z[idx] = zt;
                                base_zu8[idx] = (uint8_t)zi;
                                base_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                            }
                        } else if (d0 <= -2.15f && d1 <= -2.15f && d2 <= -2.15f && d3 <= -2.15f) {
                            if (zt < v->int_z[idx]) {
                                v->int_z[idx] = zt; base_zu8[idx] = (uint8_t)zi;
                                base_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                                if (zt < v->ctr_z[idx]) {
                                    v->ctr_z[idx] = zt; v->ctr_zu8[idx] = (uint8_t)zi;
                                    v->ctr_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                                }
                            }
                        } else {
                            if (v->seam_cnt[idx] < 250) v->seam_cnt[idx]++;
                            if (d0 <= 0.0f && d1 <= 0.0f && d2 <= 0.0f && d3 <= 0.0f && zt < v->ctr_z[idx]) {
                                v->ctr_z[idx] = zt; v->ctr_zu8[idx] = (uint8_t)zi;
                                v->ctr_tile[idx] = (BaseTile){ ax_q, ay_q, ref, 0 };
                            }
                            float sd[4] = { d0, d1, d2, d3 };
                            int s_idx[4], sc = 0;
                            for (int e = 0; e < ne; e++) if (sd[e] > -2.15f) s_idx[sc++] = e;
                            if (sc > 2) sc = 2;
                            uint16_t st0 = 0xFFFFu, st1 = 0xFFFFu;
                            if (sc >= 1) {
                                int e = s_idx[0];
                                int db = (int)((sd[e] - 0.08f + 2.4f) * (31.0f / 4.8f) + 0.5f);
                                if (db < 0) db = 0; else if (db > 31) db = 31;
                                st0 = (uint16_t)((e_ang[e] << 5) | (uint16_t)db);
                            }
                            if (sc >= 2) {
                                int e = s_idx[1];
                                int db = (int)((sd[e] - 0.08f + 2.4f) * (31.0f / 4.8f) + 0.5f);
                                if (db < 0) db = 0; else if (db > 31) db = 31;
                                st1 = (uint16_t)((e_ang[e] << 5) | (uint16_t)db);
                            }
                            OvSlot ne_ov = { zt, ax_q, ay_q, st0, st1, ref, (uint8_t)zi };
                            OvSlot *os = &ov_slots[idx * MAX_OV_SLOTS];
                            int cnt = ov_cnt[idx];
                            if (cnt < max_ov_layers) {
                                os[cnt++] = ne_ov;
                                for (int k = cnt - 1; k > 0 && os[k].z > os[k - 1].z; k--) {
                                    OvSlot tmp = os[k]; os[k] = os[k - 1]; os[k - 1] = tmp;
                                }
                                ov_cnt[idx] = (uint8_t)cnt;
                            } else if (zt < os[0].z) {
                                os[0] = ne_ov;
                                for (int k = 0; k + 1 < cnt && os[k].z < os[k + 1].z; k++) {
                                    OvSlot tmp = os[k]; os[k] = os[k + 1]; os[k + 1] = tmp;
                                }
                            }
                        }
                    }
                }
                d0 += ea4[0]; d1 += ea4[1]; d2 += ea4[2];
                if (ne == 4) d3 += ea4[3];
                zt += za4;
                iw_cur += diwx4; uw_cur += duwx4; vw_cur += dvwx4;
            }
            for (int e = 0; e < ne; e++) row_d[e] += eb4[e];
            row_z += zb4;
            row_iw += diwy4; row_uw += duwy4; row_vw += dvwy4;
        }
    }

    float yaw = hud ? hud->yaw_rad : 0.0f;
    float pitch = hud ? hud->pitch_rad : 0.0f;
    int sky_xoff = ((int)(-yaw * (768.0f / (float)(2.0 * M_PI))) % 768 + 768) % 768;
    int sky_yoff = (int)(pitch * 220.0f);
    int max_ov_used = 0;
    for (int ty = 0; ty < 224; ty++) {
        int sy_base = (ty * 4) * SKY_H / 896 + sky_yoff;
        if (sy_base < 0) sy_base = 0; else if (sy_base > SKY_H - 16) sy_base = SKY_H - 16;
        int ay_sky = ((sy_base & ~3) + (ty & 3) * 4) * 4;
        int ro = ty * DTW;
        for (int tx = 0; tx < DTW; tx++) {
            int i = ro + tx;
            if (vpu_1x1_mode) {
                uint8_t c = ov_cnt[i];
                if (c > max_ov_used) max_ov_used = c;
                if (v->seam_cnt[i] >= 2 && v->ctr_z[i] < v->int_z[i]) {
                    v->int_z[i]  = v->ctr_z[i];
                    base_tile[i] = v->ctr_tile[i];
                    base_zu8[i]  = v->ctr_zu8[i];
                }
            }
            if (v->int_z[i] >= 1e29f) {
                int sx = (sky_xoff + ((tx * 4) % 768)) % 1152;
                base_tile[i] = (BaseTile){ (int16_t)(sx * 4), (int16_t)ay_sky, 15, 0 };
            }
        }
    }
    if (max_ov_used > max_ov_layers) max_ov_used = max_ov_layers;

    /* Bin sprites into job[cur] on Main Thread (still overlapped with NVDEC worker finishing prev!) */
    memset(job->spr_layer[0], 0, (size_t)224 * DTW * sizeof(SprTile));
    memset(job->spr_layer[1], 0, (size_t)224 * DTW * sizeof(SprTile));
    job->has_spr[0] = 0; job->has_spr[1] = 0;
    if (!show_zbuf && n_sprites > 0) {
        for (uint32_t si = 0; si < n_sprites; si++) {
            const DoomSpriteInst *sp = &sprites[si];
            if (sp->spr_idx < 0 || sp->spr_idx >= v->n_sprites) continue;
            const AtlasTex *at = &v->spr_atlas[sp->spr_idx];
            if (at->num_mips == 0 || sp->sx1 <= sp->sx0 + 1.0f || sp->sy1 <= sp->sy0 + 1.0f) continue;

            int ml = 0;
            if (at->num_mips >= 2 && (sp->sy1 - sp->sy0) < (float)at->mh[1] * 1.45f) ml = 1;
            int smw = at->mw[ml], smh = at->mh[ml], smx = at->mx[ml], smy = at->my[ml];

            int tx0 = (int)floorf(sp->sx0) >> 2, tx1 = (int)ceilf(sp->sx1) >> 2;
            int ty0 = (int)floorf(sp->sy0) >> 2, ty1 = (int)ceilf(sp->sy1) >> 2;
            if (tx0 < 0) tx0 = 0;
            if (tx1 >= DTW) tx1 = DTW - 1;
            if (ty0 < 0) ty0 = 0;
            if (ty1 >= 224) ty1 = 223;
            if (tx0 > tx1 || ty0 > ty1) continue;

            int target_layer = 0;
            if (sp->is_weapon) {
                for (int ty = ty0; ty <= ty1 && target_layer == 0; ty++)
                    for (int tx = tx0; tx <= tx1; tx++)
                        if (job->spr_layer[0][ty * DTW + tx].active) { target_layer = 1; break; }
            }

            float inv_sw = (float)smw / (sp->sx1 - sp->sx0);
            float inv_sh = (float)smh / (sp->sy1 - sp->sy0);
            for (int ty = ty0; ty <= ty1; ty++) {
                float py = (float)(ty * 4);
                float av = (py - sp->sy0) * inv_sh;
                if (av < -2.0f || av >= (float)smh) continue;
                int ayi = (int)(av + 0.5f);
                if (ayi < 0) ayi = 0; else if (ayi > smh - 4) ayi = smh - 4;
                if (ayi < 0) ayi = 0;
                int ay_q = (smy + ayi) * 4;
                int ro = ty * DTW;
                for (int tx = tx0; tx <= tx1; tx++) {
                    int idx = ro + tx;
                    if (!sp->is_weapon && sp->z_log > v->ctr_z[idx] + 0.5f) continue;
                    float px = (float)(tx * 4);
                    float au = (px - sp->sx0) * inv_sw;
                    if (au < -2.0f || au >= (float)smw) continue;
                    int axi = (int)(au + 0.5f);
                    if (axi < 0) axi = 0; else if (axi > smw - 4) axi = smw - 4;
                    if (axi < 0) axi = 0;
                    job->spr_layer[target_layer][idx] = (SprTile){
                        (int16_t)((smx + axi) * 4), (int16_t)ay_q, sp->light_lvl, 1
                    };
                    job->has_spr[target_layer] = 1;
                }
            }
        }
    }
    job->max_ov_used = max_ov_used;
    job->show_zbuf   = show_zbuf;
    if (hud) job->hud = *hud; else memset(&job->hud, 0, sizeof(job->hud));
    job->bin_ms = (vpu_now_s() - tb0) * 1e3;

    /* 2. Handshake with Dedicated NVDEC Worker Thread (Concurrent NVENC || NVDEC!) */
    if (v->worker_started) {
        pthread_mutex_lock(&v->mtx);
        while (v->worker_busy) pthread_cond_wait(&v->cv_done, &v->mtx);
        int ret_slot;
        if (!v->has_prev) {
            /* Cold frame 0: dispatch and wait synchronously so output is immediately valid */
            v->worker_slot = cur;
            v->worker_busy = 1;
            pthread_cond_signal(&v->cv_work);
            while (v->worker_busy) pthread_cond_wait(&v->cv_done, &v->mtx);
            ret_slot = cur;
            v->prev_slot = cur;
            v->next_slot = cur ^ 1;
            v->has_prev = 1;
            /* Pre-launch next? No, Frame 1 will overlap Frame 0's successor cleanly! */
        } else {
            /* Steady-state double-buffered overlap: return prev completed NV12 & fire cur async! */
            ret_slot = v->prev_slot;
            v->worker_slot = cur;
            v->worker_busy = 1;
            v->prev_slot = cur;
            v->next_slot = cur ^ 1;
            pthread_cond_signal(&v->cv_work);
        }
        pthread_mutex_unlock(&v->mtx);

        const VpuJob *rj = &v->jobs[ret_slot];
        if (out_y)  *out_y  = v->h_out_y[ret_slot];
        if (out_uv) *out_uv = v->h_out_uv[ret_slot];
        if (stats) {
            stats->bin_ms       = job->bin_ms;
            stats->cavlc_ms     = rj->cavlc_ms;
            stats->nvdec_ms     = rj->nvdec_ms;
            stats->nvdec_ops    = rj->nvdec_ops;
            stats->layers_exec  = rj->layers_exec;
            stats->max_edge_mbs = rj->max_edge_mbs;
        }
    } else {
        execute_vpu_job(v, cur);
        if (out_y)  *out_y  = v->h_out_y[cur];
        if (out_uv) *out_uv = v->h_out_uv[cur];
        if (stats) {
            stats->bin_ms       = job->bin_ms;
            stats->cavlc_ms     = job->cavlc_ms;
            stats->nvdec_ms     = job->nvdec_ms;
            stats->nvdec_ops    = job->nvdec_ops;
            stats->layers_exec  = job->layers_exec;
            stats->max_edge_mbs = job->max_edge_mbs;
        }
    }
}
