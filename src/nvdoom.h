#ifndef NVDOOM_HEADER_H
#define NVDOOM_HEADER_H

#include <stdint.h>
#include <stddef.h>
#include "ffnvcodec/dynlink_cuda.h"

/* ============================================================================
 * NVDOOM-1080p: Playable DOOM Engine on 1080p NVENC + 1080p NVDEC ONLY
 *   - 0 CUDA kernels, 0 GPU 3D/GLSL/Vulkan shaders
 *   - 1080p NVENC ME-Only 3D Vertex Transform Shader (Mode B 13-bit base-64)
 *   - 1080p NVDEC 16-Register H.264 Level 5.1 VPU-Stencil 1x1 Rasterizer:
 *       R0  = LT_STENCIL (4,096 1x1-px half-plane stencils + IN/OUT + 256 Z)
 *       R1  = LT_WALLS_0 (native DOOM.WAD composite wall textures + mips)
 *       R2  = CONST_255  (ALU complement plane)
 *       R3  = LT_WALLS_1 (overflow DOOM.WAD wall textures + mips)
 *       R4  = Z_BUF      (live 1x1-px hardware depth buffer on Z key)
 *       R5  = COLOR_BUF  (live 1x1-px hardware framebuffer)
 *       R6  = ALU_TMP
 *       R7  = LT_FLATS   (up to 48 DOOM.WAD 64x64 floor/ceiling flats + mips)
 *       R8  = LT_SPR_RGB (DOOM.WAD enemies, pickups, barrels, 3x HUD weapons)
 *       R9  = LT_SPR_MSK (1:1 aligned 1x1-px alpha masks: 0=OPAQUE, 255=TRANS)
 *       R10 = LT_HUD     (DOOM.WAD 6x STBAR, STTNUM, STFST faces, STKEYS, font)
 *       R11..R14         (Overlay/Sprite fetch & ALU MUX scratch)
 *       R15 = LT_SKY     (DOOM.WAD SKY1..SKY4 panoramic sky + HUD tint swatches)
 * ============================================================================ */

#define NVDOOM_W        1920
#define NVDOOM_H        1080
#define NVDOOM_MBW      120
#define NVDOOM_MBH      68
#define NVDOOM_TW       480
#define NVDOOM_TH       270
#define NVDOOM_BAND0_Y  0
#define NVDOOM_BAND1_Y  576
#define NVDOOM_BAND_H   448

#define NVDOOM_SCALE    (1.0f / 32.0f) /* 32 DOOM units = 1.0 world unit */
#define NVDOOM_MAX_PRIMS     4096
#define NVDOOM_MAX_WALL_TEX  96
#define NVDOOM_MAX_FLATS     64
#define NVDOOM_MAX_SPRITES   96
#define NVDOOM_MAX_THINGS    512
#define NVDOOM_MAX_DOORS     128
#define NVDOOM_MAX_PROJ      64
#define NVDOOM_MAX_FX        64

/* --- WAD Data Structures --- */
#pragma pack(push, 1)
typedef struct { char id[4]; int32_t nlumps; int32_t dirofs; } WadHdr;
typedef struct { int32_t filepos; int32_t size; char name[8]; } WadLump;
typedef struct { int16_t x, y, angle, type, flags; } WadThing;
typedef struct { int16_t v1, v2, flags, special, tag, right_sd, left_sd; } WadLinedef;
typedef struct { int16_t xoff, yoff; char upper[8], lower[8], middle[8]; int16_t sector; } WadSidedef;
typedef struct { int16_t x, y; } WadVert;
typedef struct { int16_t v1, v2, angle, linedef, dir, offset; } WadSeg;
typedef struct { int16_t count, first; } WadSSector;
typedef struct { int16_t x, y, dx, dy; int16_t bbox[2][4]; uint16_t child[2]; } WadNode;
typedef struct { int16_t floor_h, ceil_h; char floor_tex[8], ceil_tex[8]; int16_t light, special, tag; } WadSector;
#pragma pack(pop)

/* Decoded RGB + optional alpha image from DOOM.WAD */
typedef struct {
    char     name[9];
    int      w, h;
    int      left_off, top_off;
    uint8_t *rgb;   /* w * h * 3 */
    uint8_t *mask;  /* w * h (0 = opaque, 255 = transparent), NULL for walls/flats */
} WadImage;

/* Packed atlas rect inside one of R1/R3/R7/R8(+R9) dual 1920x448 bands */
typedef struct {
    uint8_t  reg_slot; /* 0 = R1 (WALL0), 1 = R3 (WALL1), 2 = R7 (FLATS), 3 = R8/R9 (SPRITES) */
    uint8_t  num_mips;
    uint16_t orig_w, orig_h;
    int16_t  left_off, top_off;
    /* Up to 4 mip levels: [0]=full (or 3x weapon), [1]=1/2, [2]=1/4, [3]=1/8 */
    uint16_t mx[4], my[4], mw[4], mh[4];
} AtlasTex;

/* BSP convex subsector floor/ceiling polygon (triangulated fan) */
typedef struct {
    int   sector;
    int   n_verts;
    float x[32]; /* DOOM world X */
    float y[32]; /* DOOM world Y */
} SubsectorPoly;

/* Loaded DOOM.WAD Archive + Active Map */
typedef struct {
    uint8_t  *data;
    size_t    size;
    WadLump  *dir;
    int       nlumps;
    uint8_t   pal[256][3]; /* PLAYPAL palette 0 */

    /* Active map raw + runtime arrays */
    char        map_name[9];
    int         episode, mission;
    int         n_things, n_lines, n_sides, n_verts, n_segs, n_ssec, n_nodes, n_secs;
    WadThing   *things;
    WadLinedef *lines;
    WadSidedef *sides;
    WadVert    *verts;
    WadSeg     *segs;
    WadSSector *ssec;
    WadNode    *nodes;
    WadSector  *secs;

    /* Live mutable sector heights/lights (for doors, lifts, flicker!) */
    float *sec_floor;
    float *sec_ceil;
    float *sec_orig_floor;
    float *sec_orig_ceil;
    int   *sec_light;
    int   *sec_floor_idx; /* index into flat_imgs (-1 if F_SKY) */
    int   *sec_ceil_idx;  /* index into flat_imgs (-1 if F_SKY) */
    int   *sec_is_sky_ceil;

    /* Per-sidedef resolved wall texture indices (-1 = none) */
    int   *sd_upper_idx;
    int   *sd_lower_idx;
    int   *sd_mid_idx;

    /* Watertight BSP subsector polygons */
    SubsectorPoly *ss_polys;
    int            n_ss_polys;
    float          map_cx, map_cy, map_cz;

    /* Per-level unique decoded textures */
    WadImage wall_imgs[NVDOOM_MAX_WALL_TEX];
    int      n_walls;
    WadImage flat_imgs[NVDOOM_MAX_FLATS];
    int      n_flats;
    WadImage spr_imgs[NVDOOM_MAX_SPRITES];
    int      n_sprites;
    WadImage sky_img;

    /* Genuine DOOM.WAD Status Bar + HUD patches */
    WadImage stbar_img;
    WadImage sttnum[12];  /* 0..9, %, - */
    WadImage stfst[6];    /* healthy -> bloody -> dead */
    WadImage stkeys[3];   /* blue, yellow, red keycard */
} DoomWad;

/* 3D Vertex sent to 1080p NVENC ME-Only Vertex Shader */
typedef struct {
    float x, y, z;
    float u, v;
} DoomVert3D;

/* World 3D Primitive (3-edge tri or 4-edge convex quad) for 1080p NVDEC VPU */
typedef struct {
    int      n_edges;
    float    ea[4], eb[4], ec[4]; /* Outward unit normals in 1920x1080 pixel space (<=0 inside) */
    float    za, zb, zc;          /* Screen-space log depth plane [8..232] */
    float    x0, y0, iw0, u0w, v0w;
    float    x1, y1, iw1, u1w, v1w;
    float    x2, y2, iw2, u2w, v2w;
    float    invA;
    float    duwx, duwy, dvwx, dvwy, diwx, diwy;
    int      min_tx, max_tx, min_ty, max_ty; /* 4x4 tile bbox [0..479]x[0..269] */
    uint16_t tex_idx;   /* Index into AtlasTex array (walls or flats) */
    uint8_t  atlas_grp; /* 0 = wall (R1/R3), 1 = flat (R7) */
    uint8_t  light_lvl; /* 0..4 DOOM sector light bucket -> H.264 WP slot! */
    uint8_t  is_mid_cut;/* 1 if two-sided mid-texture */
} DoomPrim;

/* Screen-space Sprite / Weapon Viewmodel Instance for 1x1-px NVDEC R8/R9 Alpha-Cutout */
typedef struct {
    int      spr_idx;   /* Index into DoomWad.spr_imgs / VPU sprite atlas */
    float    sx0, sy0;  /* Top-left screen pixel */
    float    sx1, sy1;  /* Bottom-right screen pixel */
    float    z_log;     /* Log depth [1..250] (0.5f for first-person weapon!) */
    uint8_t  light_lvl; /* 0..4 DOOM sector light bucket */
    uint8_t  is_weapon; /* 1 if first-person HUD weapon */
} DoomSpriteInst;

/* Live HUD + STBAR state passed to Final NVDEC B-frame */
typedef struct {
    int   health;
    int   armor;
    int   ammo;
    int   weapon;       /* 0=Fist, 1=Pistol, 2=Shotgun, 3=Chaingun */
    int   has_weapon[4];
    int   has_key[3];   /* 0=Blue, 1=Yellow, 2=Red */
    float pain_flash;   /* 0..1 -> NVDEC L0 WP red tint! */
    float bonus_flash;  /* 0..1 -> NVDEC L0 WP gold/bright flash! */
    float yaw_rad;
    float pitch_rad;
    char  hud_line0[128];
    char  hud_line1[128];
    char  hud_line2[128];
    char  msg[96];
    int   show_hud;
} DoomHudState;

/* Frame Telemetry & Provenance Stats */
typedef struct {
    double   nvenc_ms;
    double   bin_ms;
    double   cavlc_ms;
    double   nvdec_ms;
    double   blit_ms;
    double   total_ms;
    uint32_t verts_total;
    uint32_t verts_uniq;
    uint32_t nvenc_batches;
    uint32_t nvenc_mv_errs;
    uint32_t prims_sub;
    uint32_t prims_vis;
    uint32_t sprites_vis;
    uint32_t nvdec_ops;
    uint32_t layers_exec;
    uint32_t max_edge_mbs;
} DoomStats;

typedef struct {
    int sm_pct, mem_pct, enc_pct, dec_pct, power_w, temp_c, valid;
} NvmlInfo;

/* Full-range BT.601 RGB -> YCbCr */
static inline void doom_rgb_to_ycbcr(uint8_t r, uint8_t g, uint8_t b, uint8_t *y, uint8_t *cb, uint8_t *cr) {
    int yi  = (  77 * r + 150 * g +  29 * b + 128) >> 8;
    int cbi = ((-43 * r -  85 * g + 128 * b + 128) >> 8) + 128;
    int cri = ((128 * r - 107 * g -  21 * b + 128) >> 8) + 128;
    *y  = (uint8_t)(yi  < 0 ? 0 : (yi  > 255 ? 255 : yi));
    *cb = (uint8_t)(cbi < 0 ? 0 : (cbi > 255 ? 255 : cbi));
    *cr = (uint8_t)(cri < 0 ? 0 : (cri > 255 ? 255 : cri));
}

/* --- Module APIs --- */
/* doom_wad.c */
int  doom_wad_open(DoomWad *w, const char *path);
void doom_wad_close(DoomWad *w);
int  doom_wad_load_map(DoomWad *w, const char *map_name);
int  doom_wad_find_sprite(DoomWad *w, const char *lump_name);
int  doom_wad_point_sector(const DoomWad *w, float x, float y);

/* doom_nvenc_vs.c */
typedef struct DoomNvencVS DoomNvencVS;
DoomNvencVS *doom_vs_create(void *libcuda, CUcontext cu_ctx);
void         doom_vs_destroy(DoomNvencVS *vs);
void         doom_vs_set_sabotage(DoomNvencVS *vs, int enable);
int          doom_vs_get_sabotage(const DoomNvencVS *vs);
void         doom_vs_transform(DoomNvencVS *vs, uint64_t mesh_ver,
                               const DoomVert3D *verts, uint32_t count,
                               float ox, float oy, float oz,
                               const float mvp_rm[16],
                               float (*out_clip)[4],
                               uint32_t *out_uniq, uint32_t *out_batches, uint32_t *out_mv_errs);

/* doom_nvdec_vpu.c */
typedef struct DoomNvdecVPU DoomNvdecVPU;
DoomNvdecVPU *doom_vpu_create(void *libcuda, CUcontext cu_ctx);
void          doom_vpu_destroy(DoomNvdecVPU *v);
void          doom_vpu_flush(DoomNvdecVPU *v);
void          doom_vpu_set_sabotage(DoomNvdecVPU *v, int enable);
int           doom_vpu_get_sabotage(const DoomNvdecVPU *v);
void          doom_vpu_upload_level(DoomNvdecVPU *v, const DoomWad *w);
void          doom_vpu_render_frame(DoomNvdecVPU *v,
                                    const DoomPrim *prims, uint32_t n_prims,
                                    const DoomSpriteInst *sprites, uint32_t n_sprites,
                                    const DoomHudState *hud,
                                    int vpu_1x1_mode, int max_ov_layers, int show_zbuf,
                                    uint8_t **out_y, uint8_t **out_uv,
                                    DoomStats *stats);

/* doom_game.c */
typedef struct DoomGame DoomGame;
DoomGame *doom_game_create(const char *wad_path, const char *start_map, void *libcuda, CUcontext cu_ctx);
void      doom_game_destroy(DoomGame *g);
int       doom_game_load_map(DoomGame *g, const char *map_name);
void      doom_game_next_map(DoomGame *g, int delta);
void      doom_game_update(DoomGame *g, float dt, int move_f, int move_r, int run, int fire, int use_btn);
void      doom_game_look(DoomGame *g, float dyaw, float dpitch);
void      doom_game_select_weapon(DoomGame *g, int slot);
void      doom_game_toggle_god(DoomGame *g);
void      doom_game_render(DoomGame *g, double fps_ema, const NvmlInfo *nvml,
                           int vpu_1x1_mode, int max_ov_layers, int show_zbuf,
                           uint8_t **out_y, uint8_t **out_uv, DoomStats *out_stats);
void      doom_game_set_sabotage(DoomGame *g, int sab_enc, int sab_dec);
void      doom_game_get_sabotage(const DoomGame *g, int *sab_enc, int *sab_dec);
const char *doom_game_map_name(const DoomGame *g);

#endif /* NVDOOM_HEADER_H */
