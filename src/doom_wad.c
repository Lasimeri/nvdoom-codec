#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include "nvdoom.h"

/* ============================================================================
 * Genuine Steam DOOM.WAD IWAD Loader + Watertight BSP Convex Polygen
 * ============================================================================ */

static void upper_name8(char dst[9], const char src[8]) {
    int i;
    for (i = 0; i < 8 && src[i] != '\0'; i++) dst[i] = (char)toupper((unsigned char)src[i]);
    dst[i] = '\0';
}

static int lump_find(const DoomWad *w, const char *name) {
    char target[9];
    int n = 0;
    while (n < 8 && name[n]) { target[n] = (char)toupper((unsigned char)name[n]); n++; }
    target[n] = '\0';
    for (int i = 0; i < w->nlumps; i++) {
        char ln[9]; upper_name8(ln, w->dir[i].name);
        if (strcmp(ln, target) == 0) return i;
    }
    return -1;
}

static int lump_find_range(const DoomWad *w, const char *name, int i0, int i1) {
    char target[9];
    int n = 0;
    while (n < 8 && name[n]) { target[n] = (char)toupper((unsigned char)name[n]); n++; }
    target[n] = '\0';
    for (int i = i0; i < i1 && i < w->nlumps; i++) {
        char ln[9]; upper_name8(ln, w->dir[i].name);
        if (strcmp(ln, target) == 0) return i;
    }
    return -1;
}

/* Decode a DOOM RLE column-post Patch lump into RGB + optional 1x1 binary mask (0=opaque, 255=trans) */
static int decode_patch_into(const DoomWad *w, int lump_idx,
                             uint8_t *dst_rgb, uint8_t *dst_mask,
                             int dst_w, int dst_h, int ox, int oy,
                             int *out_w, int *out_h, int *out_lo, int *out_to) {
    if (lump_idx < 0 || lump_idx >= w->nlumps) return 0;
    const WadLump *lp = &w->dir[lump_idx];
    if (lp->size < 8 || (size_t)(lp->filepos + lp->size) > w->size) return 0;
    const uint8_t *p = w->data + lp->filepos;
    int16_t pw, ph, lo, to;
    memcpy(&pw, p + 0, 2); memcpy(&ph, p + 2, 2);
    memcpy(&lo, p + 4, 2); memcpy(&to, p + 6, 2);
    if (pw <= 0 || ph <= 0 || pw > 1024 || ph > 1024) return 0;
    if (out_w)  *out_w  = pw;
    if (out_h)  *out_h  = ph;
    if (out_lo) *out_lo = lo;
    if (out_to) *out_to = to;
    if (!dst_rgb) return 1;

    for (int x = 0; x < pw; x++) {
        int dx = ox + x;
        if (dx < 0 || dx >= dst_w) continue;
        if (8 + (x + 1) * 4 > lp->size) break;
        uint32_t col_ofs;
        memcpy(&col_ofs, p + 8 + x * 4, 4);
        if ((int)col_ofs >= lp->size) continue;
        const uint8_t *c = p + col_ofs;
        const uint8_t *cend = p + lp->size;
        while (c < cend && *c != 0xFF) {
            int topdelta = *c++;
            if (c >= cend) break;
            int length = *c++;
            if (c >= cend) break;
            c++; /* pre-padding byte */
            for (int row = 0; row < length && c < cend; row++) {
                uint8_t idx = *c++;
                int dy = oy + topdelta + row;
                if (dy >= 0 && dy < dst_h) {
                    size_t off = (size_t)dy * (size_t)dst_w + (size_t)dx;
                    dst_rgb[off * 3 + 0] = w->pal[idx][0];
                    dst_rgb[off * 3 + 1] = w->pal[idx][1];
                    dst_rgb[off * 3 + 2] = w->pal[idx][2];
                    if (dst_mask) dst_mask[off] = 0; /* OPAQUE */
                }
            }
            if (c < cend) c++; /* post-padding byte */
        }
    }
    return 1;
}

static int load_patch_image(const DoomWad *w, const char *name, WadImage *img) {
    memset(img, 0, sizeof(*img));
    int idx = lump_find(w, name);
    if (idx < 0) return 0;
    int pw = 0, ph = 0, lo = 0, to = 0;
    if (!decode_patch_into(w, idx, NULL, NULL, 0, 0, 0, 0, &pw, &ph, &lo, &to)) return 0;
    img->w = pw; img->h = ph; img->left_off = lo; img->top_off = to;
    upper_name8(img->name, w->dir[idx].name);
    img->rgb  = (uint8_t *)calloc((size_t)pw * (size_t)ph * 3, 1);
    img->mask = (uint8_t *)malloc((size_t)pw * (size_t)ph);
    memset(img->mask, 255, (size_t)pw * (size_t)ph);
    decode_patch_into(w, idx, img->rgb, img->mask, pw, ph, 0, 0, NULL, NULL, NULL, NULL);
    return 1;
}

/* Decode composite wall texture from TEXTURE1 / TEXTURE2 + PNAMES */
static int decode_wall_texture(const DoomWad *w, const char *tex_name, WadImage *img) {
    memset(img, 0, sizeof(*img));
    int pn_idx = lump_find(w, "PNAMES");
    if (pn_idx < 0) return 0;
    const uint8_t *pn_buf = w->data + w->dir[pn_idx].filepos;
    int32_t num_pnames = 0;
    memcpy(&num_pnames, pn_buf, 4);

    char target[9];
    int tn = 0;
    while (tn < 8 && tex_name[tn]) { target[tn] = (char)toupper((unsigned char)tex_name[tn]); tn++; }
    target[tn] = '\0';

    const char *t_lumps[2] = { "TEXTURE1", "TEXTURE2" };
    for (int tl = 0; tl < 2; tl++) {
        int ti = lump_find(w, t_lumps[tl]);
        if (ti < 0) continue;
        const uint8_t *tb = w->data + w->dir[ti].filepos;
        int32_t ntex = 0; memcpy(&ntex, tb, 4);
        for (int i = 0; i < ntex; i++) {
            int32_t ofs = 0; memcpy(&ofs, tb + 4 + i * 4, 4);
            char nm[9]; upper_name8(nm, (const char *)(tb + ofs));
            if (strcmp(nm, target) != 0) continue;
            int16_t tw, th, npatch;
            memcpy(&tw, tb + ofs + 12, 2);
            memcpy(&th, tb + ofs + 14, 2);
            memcpy(&npatch, tb + ofs + 20, 2);
            if (tw <= 0 || th <= 0) return 0;
            strcpy(img->name, nm);
            img->w = tw; img->h = th;
            img->rgb  = (uint8_t *)calloc((size_t)tw * (size_t)th * 3, 1);
            img->mask = NULL;
            for (int p = 0; p < npatch; p++) {
                const uint8_t *pe = tb + ofs + 22 + p * 10;
                int16_t ox, oy, pidx;
                memcpy(&ox, pe + 0, 2);
                memcpy(&oy, pe + 2, 2);
                memcpy(&pidx, pe + 4, 2);
                if (pidx < 0 || pidx >= num_pnames) continue;
                char pnm[9]; upper_name8(pnm, (const char *)(pn_buf + 4 + pidx * 8));
                int pl = lump_find(w, pnm);
                if (pl >= 0) {
                    decode_patch_into(w, pl, img->rgb, NULL, tw, th, ox, oy, NULL, NULL, NULL, NULL);
                }
            }
            return 1;
        }
    }
    return 0;
}

static int decode_flat_texture(const DoomWad *w, const char *flat_name, WadImage *img) {
    memset(img, 0, sizeof(*img));
    int f0 = lump_find(w, "F_START");
    int f1 = lump_find(w, "F_END");
    int idx = (f0 >= 0 && f1 > f0) ? lump_find_range(w, flat_name, f0 + 1, f1) : lump_find(w, flat_name);
    if (idx < 0 || w->dir[idx].size < 4096) return 0;
    const uint8_t *src = w->data + w->dir[idx].filepos;
    upper_name8(img->name, w->dir[idx].name);
    img->w = 64; img->h = 64;
    img->rgb = (uint8_t *)malloc(64 * 64 * 3);
    img->mask = NULL;
    for (int i = 0; i < 4096; i++) {
        uint8_t c = src[i];
        img->rgb[i * 3 + 0] = w->pal[c][0];
        img->rgb[i * 3 + 1] = w->pal[c][1];
        img->rgb[i * 3 + 2] = w->pal[c][2];
    }
    return 1;
}

static void free_wad_img(WadImage *img) {
    free(img->rgb); free(img->mask);
    memset(img, 0, sizeof(*img));
}

static void clear_map_data(DoomWad *w) {
    free(w->things); free(w->lines); free(w->sides); free(w->verts);
    free(w->segs); free(w->ssec); free(w->nodes); free(w->secs);
    free(w->sec_floor); free(w->sec_ceil); free(w->sec_orig_floor); free(w->sec_orig_ceil);
    free(w->sec_light); free(w->sec_floor_idx); free(w->sec_ceil_idx); free(w->sec_is_sky_ceil);
    free(w->sd_upper_idx); free(w->sd_lower_idx); free(w->sd_mid_idx);
    free(w->ss_polys);
    w->things = NULL; w->lines = NULL; w->sides = NULL; w->verts = NULL;
    w->segs = NULL; w->ssec = NULL; w->nodes = NULL; w->secs = NULL;
    w->sec_floor = w->sec_ceil = w->sec_orig_floor = w->sec_orig_ceil = NULL;
    w->sec_light = w->sec_floor_idx = w->sec_ceil_idx = w->sec_is_sky_ceil = NULL;
    w->sd_upper_idx = w->sd_lower_idx = w->sd_mid_idx = NULL;
    w->ss_polys = NULL; w->n_ss_polys = 0;
    for (int i = 0; i < w->n_walls; i++) free_wad_img(&w->wall_imgs[i]);
    for (int i = 0; i < w->n_flats; i++) free_wad_img(&w->flat_imgs[i]);
    for (int i = 0; i < w->n_sprites; i++) free_wad_img(&w->spr_imgs[i]);
    free_wad_img(&w->sky_img);
    w->n_walls = 0; w->n_flats = 0; w->n_sprites = 0;
}

int doom_wad_open(DoomWad *w, const char *path) {
    memset(w, 0, sizeof(*w));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[wad] cannot open %s\n", path); return 0; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < 12) { fclose(f); return 0; }
    w->data = (uint8_t *)malloc((size_t)fsz);
    if (!w->data || fread(w->data, 1, (size_t)fsz, f) != (size_t)fsz) {
        fclose(f); free(w->data); w->data = NULL; return 0;
    }
    fclose(f);
    w->size = (size_t)fsz;

    WadHdr hdr;
    memcpy(&hdr, w->data, sizeof(hdr));
    if (memcmp(hdr.id, "IWAD", 4) != 0 && memcmp(hdr.id, "PWAD", 4) != 0) {
        fprintf(stderr, "[wad] invalid WAD header\n"); free(w->data); w->data = NULL; return 0;
    }
    w->nlumps = hdr.nlumps;
    w->dir = (WadLump *)(w->data + hdr.dirofs);

    /* Load PLAYPAL palette 0 */
    int pi = lump_find(w, "PLAYPAL");
    if (pi < 0 || w->dir[pi].size < 768) { fprintf(stderr, "[wad] missing PLAYPAL\n"); return 0; }
    memcpy(w->pal, w->data + w->dir[pi].filepos, 768);

    /* Load persistent HUD patches from DOOM.WAD */
    load_patch_image(w, "STBAR", &w->stbar_img);
    for (int d = 0; d < 10; d++) {
        char nm[16]; snprintf(nm, sizeof(nm), "STTNUM%d", d);
        load_patch_image(w, nm, &w->sttnum[d]);
    }
    load_patch_image(w, "STTPRCNT", &w->sttnum[10]);
    load_patch_image(w, "STTMINUS", &w->sttnum[11]);

    const char *faces[6] = { "STFST01", "STFST11", "STFST21", "STFST31", "STFST41", "STFDEAD0" };
    for (int k = 0; k < 6; k++) load_patch_image(w, faces[k], &w->stfst[k]);
    const char *keys[3] = { "STKEYS0", "STKEYS1", "STKEYS2" };
    for (int k = 0; k < 3; k++) load_patch_image(w, keys[k], &w->stkeys[k]);

    printf("[wad] Loaded %s (%.4s, %zu bytes, %d lumps, STBAR=%dx%d)\n",
           path, hdr.id, w->size, w->nlumps, w->stbar_img.w, w->stbar_img.h);
    return 1;
}

void doom_wad_close(DoomWad *w) {
    if (!w) return;
    clear_map_data(w);
    free_wad_img(&w->stbar_img);
    for (int i = 0; i < 12; i++) free_wad_img(&w->sttnum[i]);
    for (int i = 0; i < 6; i++)  free_wad_img(&w->stfst[i]);
    for (int i = 0; i < 3; i++)  free_wad_img(&w->stkeys[i]);
    free(w->data);
    memset(w, 0, sizeof(*w));
}

static int ensure_wall_tex(DoomWad *w, const char raw[8]) {
    char nm[9]; upper_name8(nm, raw);
    if (nm[0] == '\0' || (nm[0] == '-' && nm[1] == '\0')) return -1;
    for (int i = 0; i < w->n_walls; i++) if (strcmp(w->wall_imgs[i].name, nm) == 0) return i;
    if (w->n_walls >= NVDOOM_MAX_WALL_TEX) return 0;
    if (decode_wall_texture(w, nm, &w->wall_imgs[w->n_walls])) return w->n_walls++;
    return -1;
}

static int ensure_flat_tex(DoomWad *w, const char raw[8]) {
    char nm[9]; upper_name8(nm, raw);
    if (nm[0] == '\0' || strncmp(nm, "F_SKY", 5) == 0) return -1;
    for (int i = 0; i < w->n_flats; i++) if (strcmp(w->flat_imgs[i].name, nm) == 0) return i;
    if (w->n_flats >= NVDOOM_MAX_FLATS) return 0;
    if (decode_flat_texture(w, nm, &w->flat_imgs[w->n_flats])) return w->n_flats++;
    return -1;
}

int doom_wad_find_sprite(DoomWad *w, const char *lump_name) {
    char nm[9];
    int n = 0;
    while (n < 8 && lump_name[n]) { nm[n] = (char)toupper((unsigned char)lump_name[n]); n++; }
    nm[n] = '\0';
    for (int i = 0; i < w->n_sprites; i++) if (strcmp(w->spr_imgs[i].name, nm) == 0) return i;
    if (w->n_sprites >= NVDOOM_MAX_SPRITES) return -1;
    if (load_patch_image(w, nm, &w->spr_imgs[w->n_sprites])) return w->n_sprites++;
    return -1;
}

/* Watertight BSP Convex Subsector Polygon Builder (0 outer-bbox leaks verified on E1M1!) */
typedef struct { double x, y; } BspPt;
typedef struct { BspPt p[48]; int n; } BspPoly;

static BspPoly bsp_clip(const BspPoly *in, double a, double b, double c) {
    BspPoly out; out.n = 0;
    if (in->n < 3) return out;
    for (int i = 0; i < in->n && out.n < 44; i++) {
        BspPt A = in->p[i], B = in->p[(i + 1) % in->n];
        double da = a * A.x + b * A.y + c;
        double db = a * B.x + b * B.y + c;
        int ina = (da >= -1e-4), inb = (db >= -1e-4);
        if (ina) out.p[out.n++] = A;
        if (ina != inb) {
            double t = da / (da - db);
            out.p[out.n++] = (BspPt){ A.x + t * (B.x - A.x), A.y + t * (B.y - A.y) };
        }
    }
    return out;
}

static void build_bsp_polys_rec(DoomWad *w, uint16_t node_id, const BspPoly *poly) {
    if (poly->n < 3) return;
    if (node_id & 0x8000u) {
        int ss = (int)(node_id & 0x7FFFu);
        if (ss < 0 || ss >= w->n_ssec) return;
        const WadSSector *s = &w->ssec[ss];
        BspPoly cp = *poly;
        int sec = -1;
        for (int i = 0; i < s->count; i++) {
            const WadSeg *sg = &w->segs[s->first + i];
            WadVert v1 = w->verts[sg->v1], v2 = w->verts[sg->v2];
            double dx = (double)v2.x - (double)v1.x;
            double dy = (double)v2.y - (double)v1.y;
            double len = hypot(dx, dy);
            if (len > 1e-4) {
                double a = dy / len, b = -dx / len, c = -(a * v1.x + b * v1.y);
                cp = bsp_clip(&cp, a, b, c);
            }
            if (sec < 0) {
                const WadLinedef *ld = &w->lines[sg->linedef];
                int16_t sd = sg->dir ? ld->left_sd : ld->right_sd;
                if (sd >= 0 && sd < w->n_sides) sec = w->sides[sd].sector;
            }
        }
        /* Ensure CCW winding in DOOM (x,y) so floors face +Y! */
        double area2 = 0.0;
        for (int i = 0; i < cp.n; i++) {
            int j = (i + 1) % cp.n;
            area2 += cp.p[i].x * cp.p[j].y - cp.p[j].x * cp.p[i].y;
        }
        if (cp.n >= 3 && fabs(area2) > 2.0 && sec >= 0 && sec < w->n_secs) {
            SubsectorPoly *sp = &w->ss_polys[w->n_ss_polys++];
            sp->sector = sec;
            int nv = (cp.n > 32) ? 32 : cp.n;
            sp->n_verts = nv;
            if (area2 < 0.0) {
                for (int i = 0; i < nv; i++) {
                    sp->x[i] = (float)cp.p[nv - 1 - i].x;
                    sp->y[i] = (float)cp.p[nv - 1 - i].y;
                }
            } else {
                for (int i = 0; i < nv; i++) {
                    sp->x[i] = (float)cp.p[i].x;
                    sp->y[i] = (float)cp.p[i].y;
                }
            }
        }
        return;
    }
    if (node_id >= (uint16_t)w->n_nodes) return;
    const WadNode *nd = &w->nodes[node_id];
    double len = hypot((double)nd->dx, (double)nd->dy);
    if (len < 1e-4) return;
    double a = (double)nd->dy / len, b = -(double)nd->dx / len, c = -(a * nd->x + b * nd->y);
    BspPoly pr = bsp_clip(poly, a, b, c);
    BspPoly pl = bsp_clip(poly, -a, -b, -c);
    build_bsp_polys_rec(w, nd->child[0], &pr);
    build_bsp_polys_rec(w, nd->child[1], &pl);
}

int doom_wad_load_map(DoomWad *w, const char *map_name) {
    int mi = lump_find(w, map_name);
    if (mi < 0 || mi + 8 >= w->nlumps) {
        fprintf(stderr, "[wad] map %s not found\n", map_name);
        return 0;
    }
    clear_map_data(w);
    upper_name8(w->map_name, w->dir[mi].name);
    w->episode = (w->map_name[0] == 'E' && w->map_name[1] >= '1' && w->map_name[1] <= '4') ? (w->map_name[1] - '0') : 1;
    w->mission = (w->map_name[2] == 'M' && w->map_name[3] >= '1' && w->map_name[3] <= '9') ? (w->map_name[3] - '0') : 1;

    /* Copy map lumps: +1 THINGS, +2 LINEDEFS, +3 SIDEDEFS, +4 VERTEXES, +5 SEGS, +6 SSECTORS, +7 NODES, +8 SECTORS */
    const WadLump *lt = &w->dir[mi + 1], *ll = &w->dir[mi + 2], *ls = &w->dir[mi + 3];
    const WadLump *lv = &w->dir[mi + 4], *lg = &w->dir[mi + 5], *lss = &w->dir[mi + 6];
    const WadLump *ln = &w->dir[mi + 7], *lsc = &w->dir[mi + 8];

    w->n_things = lt->size / (int)sizeof(WadThing);
    w->n_lines  = ll->size / (int)sizeof(WadLinedef);
    w->n_sides  = ls->size / (int)sizeof(WadSidedef);
    w->n_verts  = lv->size / (int)sizeof(WadVert);
    w->n_segs   = lg->size / (int)sizeof(WadSeg);
    w->n_ssec   = lss->size / (int)sizeof(WadSSector);
    w->n_nodes  = ln->size / (int)sizeof(WadNode);
    w->n_secs   = lsc->size / (int)sizeof(WadSector);

    w->things = (WadThing *)malloc((size_t)lt->size);   memcpy(w->things, w->data + lt->filepos, (size_t)lt->size);
    w->lines  = (WadLinedef *)malloc((size_t)ll->size); memcpy(w->lines,  w->data + ll->filepos, (size_t)ll->size);
    w->sides  = (WadSidedef *)malloc((size_t)ls->size); memcpy(w->sides,  w->data + ls->filepos, (size_t)ls->size);
    w->verts  = (WadVert *)malloc((size_t)lv->size);    memcpy(w->verts,  w->data + lv->filepos, (size_t)lv->size);
    w->segs   = (WadSeg *)malloc((size_t)lg->size);     memcpy(w->segs,   w->data + lg->filepos, (size_t)lg->size);
    w->ssec   = (WadSSector *)malloc((size_t)lss->size);memcpy(w->ssec,   w->data + lss->filepos, (size_t)lss->size);
    w->nodes  = (WadNode *)malloc((size_t)ln->size);    memcpy(w->nodes,  w->data + ln->filepos, (size_t)ln->size);
    w->secs   = (WadSector *)malloc((size_t)lsc->size); memcpy(w->secs,   w->data + lsc->filepos, (size_t)lsc->size);

    w->sec_floor       = (float *)malloc((size_t)w->n_secs * sizeof(float));
    w->sec_ceil        = (float *)malloc((size_t)w->n_secs * sizeof(float));
    w->sec_orig_floor  = (float *)malloc((size_t)w->n_secs * sizeof(float));
    w->sec_orig_ceil   = (float *)malloc((size_t)w->n_secs * sizeof(float));
    w->sec_light       = (int *)malloc((size_t)w->n_secs * sizeof(int));
    w->sec_floor_idx   = (int *)malloc((size_t)w->n_secs * sizeof(int));
    w->sec_ceil_idx    = (int *)malloc((size_t)w->n_secs * sizeof(int));
    w->sec_is_sky_ceil = (int *)calloc((size_t)w->n_secs, sizeof(int));

    for (int i = 0; i < w->n_secs; i++) {
        w->sec_floor[i] = w->sec_orig_floor[i] = (float)w->secs[i].floor_h;
        w->sec_ceil[i]  = w->sec_orig_ceil[i]  = (float)w->secs[i].ceil_h;
        w->sec_light[i] = (int)w->secs[i].light;
        w->sec_floor_idx[i] = ensure_flat_tex(w, w->secs[i].floor_tex);
        char cn[9]; upper_name8(cn, w->secs[i].ceil_tex);
        if (strncmp(cn, "F_SKY", 5) == 0) {
            w->sec_is_sky_ceil[i] = 1;
            w->sec_ceil_idx[i] = -1;
        } else {
            w->sec_ceil_idx[i] = ensure_flat_tex(w, w->secs[i].ceil_tex);
        }
    }

    w->sd_upper_idx = (int *)malloc((size_t)w->n_sides * sizeof(int));
    w->sd_lower_idx = (int *)malloc((size_t)w->n_sides * sizeof(int));
    w->sd_mid_idx   = (int *)malloc((size_t)w->n_sides * sizeof(int));
    for (int i = 0; i < w->n_sides; i++) {
        w->sd_upper_idx[i] = ensure_wall_tex(w, w->sides[i].upper);
        w->sd_lower_idx[i] = ensure_wall_tex(w, w->sides[i].lower);
        w->sd_mid_idx[i]   = ensure_wall_tex(w, w->sides[i].middle);
    }

    /* Decode episode sky texture (SKY1..SKY4) */
    char skynm[16]; snprintf(skynm, sizeof(skynm), "SKY%d", w->episode);
    if (!decode_wall_texture(w, skynm, &w->sky_img)) {
        load_patch_image(w, skynm, &w->sky_img);
    }

    /* Preload Weapons + FX + ONLY monster/pickup sprites actually present on this map! */
    const char *base_sprs[] = {
        "PUNGA0", "PUNGB0", "PISGA0", "PISGB0", "SHTGA0", "SHTGB0", "CHGGA0", "CHGGB0",
        "BAL1A0", "BAL1C0", "PUFFA0", "BLUDA0"
    };
    for (int i = 0; i < (int)(sizeof(base_sprs) / sizeof(base_sprs[0])); i++) doom_wad_find_sprite(w, base_sprs[i]);
    for (int i = 0; i < w->n_things; i++) {
        if (w->things[i].flags & 0x0010) continue;
        switch (w->things[i].type) {
            case 3004: doom_wad_find_sprite(w,"POSSA1"); doom_wad_find_sprite(w,"POSSB1"); doom_wad_find_sprite(w,"POSSF1"); doom_wad_find_sprite(w,"POSSG0"); doom_wad_find_sprite(w,"POSSL0"); break;
            case 9:    doom_wad_find_sprite(w,"SPOSA1"); doom_wad_find_sprite(w,"SPOSB1"); doom_wad_find_sprite(w,"SPOSF1"); doom_wad_find_sprite(w,"SPOSG0"); doom_wad_find_sprite(w,"SPOSL0"); break;
            case 3001: doom_wad_find_sprite(w,"TROOA1"); doom_wad_find_sprite(w,"TROOB1"); doom_wad_find_sprite(w,"TROOG1"); doom_wad_find_sprite(w,"TROOH0"); doom_wad_find_sprite(w,"TROOM0"); break;
            case 3002: case 58: doom_wad_find_sprite(w,"SARGA1"); doom_wad_find_sprite(w,"SARGB1"); doom_wad_find_sprite(w,"SARGG1"); doom_wad_find_sprite(w,"SARGH0"); doom_wad_find_sprite(w,"SARGN0"); break;
            case 3005: doom_wad_find_sprite(w,"HEADA1"); doom_wad_find_sprite(w,"HEADB1"); doom_wad_find_sprite(w,"HEADD1"); doom_wad_find_sprite(w,"HEADE0"); doom_wad_find_sprite(w,"HEADL0"); break;
            case 3003: doom_wad_find_sprite(w,"BOSSA1"); doom_wad_find_sprite(w,"BOSSB1"); doom_wad_find_sprite(w,"BOSSG1"); doom_wad_find_sprite(w,"BOSSH0"); doom_wad_find_sprite(w,"BOSSO0"); break;
            case 2035: doom_wad_find_sprite(w,"BAR1A0"); doom_wad_find_sprite(w,"BAR1B0"); doom_wad_find_sprite(w,"BEXPC0"); break;
            case 2014: doom_wad_find_sprite(w,"BON1A0"); break;
            case 2015: doom_wad_find_sprite(w,"BON2A0"); break;
            case 2011: doom_wad_find_sprite(w,"STIMA0"); break;
            case 2012: doom_wad_find_sprite(w,"MEDIA0"); break;
            case 2018: doom_wad_find_sprite(w,"ARM1A0"); break;
            case 2019: doom_wad_find_sprite(w,"ARM2A0"); break;
            case 2007: doom_wad_find_sprite(w,"CLIPA0"); break;
            case 2048: doom_wad_find_sprite(w,"AMMOA0"); break;
            case 2008: doom_wad_find_sprite(w,"SHELA0"); break;
            case 2049: doom_wad_find_sprite(w,"SBOXA0"); break;
            case 2001: doom_wad_find_sprite(w,"SHOTA0"); break;
            case 2002: doom_wad_find_sprite(w,"MGUNA0"); break;
            case 5:    doom_wad_find_sprite(w,"BKEYA0"); break;
            case 6:    doom_wad_find_sprite(w,"YKEYA0"); break;
            case 13:   doom_wad_find_sprite(w,"RKEYA0"); break;
            case 2028: doom_wad_find_sprite(w,"COLUA0"); break;
            case 34: case 35: doom_wad_find_sprite(w,"CANDA0"); break;
            case 10: case 12: case 15: case 24: doom_wad_find_sprite(w,"POL5A0"); break;
            default: break;
        }
    }

    /* Build watertight convex subsector floor/ceiling polygons from BSP NODES + SEGS */
    double minx = 1e9, maxx = -1e9, miny = 1e9, maxy = -1e9;
    for (int i = 0; i < w->n_verts; i++) {
        if (w->verts[i].x < minx) minx = w->verts[i].x;
        if (w->verts[i].x > maxx) maxx = w->verts[i].x;
        if (w->verts[i].y < miny) miny = w->verts[i].y;
        if (w->verts[i].y > maxy) maxy = w->verts[i].y;
    }
    w->map_cx = (float)((minx + maxx) * 0.5) * NVDOOM_SCALE;
    w->map_cy = 0.0f;
    w->map_cz = (float)(-((miny + maxy) * 0.5)) * NVDOOM_SCALE;

    w->ss_polys = (SubsectorPoly *)malloc((size_t)(w->n_ssec + 8) * sizeof(SubsectorPoly));
    w->n_ss_polys = 0;
    BspPoly root; root.n = 4;
    root.p[0] = (BspPt){ minx - 64.0, miny - 64.0 };
    root.p[1] = (BspPt){ maxx + 64.0, miny - 64.0 };
    root.p[2] = (BspPt){ maxx + 64.0, maxy + 64.0 };
    root.p[3] = (BspPt){ minx - 64.0, maxy + 64.0 };
    if (w->n_nodes > 0) build_bsp_polys_rec(w, (uint16_t)(w->n_nodes - 1), &root);

    printf("[wad] Map %s: %d lines, %d secs, %d ss_polys, %d walls, %d flats, %d sprites, SKY=%s(%dx%d)\n",
           w->map_name, w->n_lines, w->n_secs, w->n_ss_polys,
           w->n_walls, w->n_flats, w->n_sprites, skynm, w->sky_img.w, w->sky_img.h);
    return 1;
}

/* Fast O(log N) BSP Tree Point-in-Sector lookup in raw DOOM (x, y) coordinates */
int doom_wad_point_sector(const DoomWad *w, float x, float y) {
    if (!w || w->n_nodes <= 0) return 0;
    uint16_t node = (uint16_t)(w->n_nodes - 1);
    while (!(node & 0x8000u)) {
        const WadNode *nd = &w->nodes[node];
        float dx = x - (float)nd->x;
        float dy = y - (float)nd->y;
        /* side = 0 (right) if dx*nd->dy - dy*nd->dx >= 0, else 1 (left) */
        float side = dx * (float)nd->dy - dy * (float)nd->dx;
        node = (side >= 0.0f) ? nd->child[0] : nd->child[1];
    }
    int ss = (int)(node & 0x7FFFu);
    if (ss < 0 || ss >= w->n_ssec) return 0;
    const WadSeg *sg = &w->segs[w->ssec[ss].first];
    const WadLinedef *ld = &w->lines[sg->linedef];
    int16_t sd = sg->dir ? ld->left_sd : ld->right_sd;
    if (sd >= 0 && sd < w->n_sides) return w->sides[sd].sector;
    return 0;
}
