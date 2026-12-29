#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "nvdoom.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * Playable DOOM Gameplay Engine + 1080p NVENC VS -> 1080p NVDEC VPU Pipeline
 * ============================================================================ */

static double game_now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef enum {
    ACT_NONE = 0,
    ACT_ZOMBIE, ACT_SHOTGUY, ACT_IMP, ACT_DEMON, ACT_CACO, ACT_BARON,
    ACT_BARREL, ACT_PROP,
    ACT_PK_HEALTH_BONUS, ACT_PK_ARMOR_BONUS, ACT_PK_STIM, ACT_PK_MEDI,
    ACT_PK_ARMOR_GREEN, ACT_PK_ARMOR_BLUE,
    ACT_PK_CLIP, ACT_PK_AMMO_BOX, ACT_PK_SHELLS, ACT_PK_SHELL_BOX,
    ACT_PK_SHOTGUN, ACT_PK_CHAINGUN,
    ACT_PK_KEY_BLUE, ACT_PK_KEY_YELLOW, ACT_PK_KEY_RED
} ActorKind;

typedef enum {
    AS_IDLE = 0, AS_CHASE, AS_ATTACK, AS_PAIN, AS_DEAD, AS_EXPLODE
} ActorState;

typedef struct {
    int        active;
    ActorKind  kind;
    ActorState state;
    float      x, y, z;      /* Raw DOOM units */
    float      radius, height;
    int        hp, max_hp;
    float      state_t;
    float      atk_cd;
    float      anim_t;
    int        spr_idle, spr_walk, spr_atk, spr_pain, spr_dead;
} Actor;

typedef struct {
    int   active;
    float x, y, z;
    float vx, vy, vz;
    float life;
    int   from_player;
    int   dmg;
    int   spr0, spr1;
} Projectile;

typedef struct {
    int   active;
    float x, y, z;
    float life;
    int   spr;
} TempFx;

typedef struct {
    int   active;
    int   sector;
    int   state;   /* 1=opening, 2=holding, 3=closing */
    float target_ceil;
    float closed_ceil;
    float hold_t;
    int   stay_open;
} DoorAnim;

/* Mesh face descriptor pairing 3D vertices transformed by 1080p NVENC VS */
typedef struct {
    uint32_t v0;
    uint8_t  nv;        /* 3 or 4 */
    uint16_t tex_idx;
    uint8_t  atlas_grp; /* 0=wall, 1=flat */
    uint8_t  light_lvl; /* 0..4 */
    int      sector;
} MeshFace;

struct DoomGame {
    DoomWad       wad;
    DoomNvencVS  *vs;
    DoomNvdecVPU *vpu;

    /* Player state (raw DOOM units) */
    float px, py, pz;   /* pz = feet height, eye = pz + 41 */
    float vz;
    float yaw;          /* radians CCW from East (+X), 90 deg = North (+Y) */
    float pitch;        /* radians [-0.55..+0.55] */
    int   health, armor, ammo;
    int   weapon;       /* 0=Fist, 1=Pistol, 2=Shotgun, 3=Chaingun */
    int   has_weapon[4];
    int   has_key[3];
    int   god_mode;
    int   kills, total_monsters;
    float fire_cd;
    float muzzle_t;
    float bob_phase;
    float bob_amp;
    float pain_flash;
    float bonus_flash;
    float nukage_t;
    float anim_t;
    char  msg[96];
    float msg_t;

    /* World entities */
    Actor      actors[NVDOOM_MAX_THINGS];
    int        n_actors;
    Projectile projs[NVDOOM_MAX_PROJ];
    TempFx     fx[NVDOOM_MAX_FX];
    DoorAnim   doors[NVDOOM_MAX_DOORS];
    int        n_doors;

    /* Dynamic 3D scene mesh submitted to 1080p NVENC ME-Only Vertex Shader */
    DoomVert3D *verts;
    float     (*clip_buf)[4];
    uint32_t    v_cnt, v_cap;
    MeshFace   *faces;
    uint32_t    f_cnt, f_cap;
    uint64_t    mesh_ver;
    int         mesh_dirty;

    /* Per-frame primitive & sprite lists for 1080p NVDEC VPU */
    DoomPrim       prims[NVDOOM_MAX_PRIMS];
    DoomSpriteInst spr_insts[256];
    DoomStats      prev_stats;
};

static void set_msg(DoomGame *g, const char *s) {
    snprintf(g->msg, sizeof(g->msg), "%s", s);
    g->msg_t = 3.2f;
}

static uint8_t light_to_bucket(int light_255, int face_bias) {
    int l = light_255 + face_bias;
    if (l < 88)  return 0;
    if (l < 132) return 1;
    if (l < 172) return 2;
    if (l < 216) return 3;
    return 4;
}

static void mesh_push_face(DoomGame *g, const DoomVert3D *v, int nv,
                           uint16_t tex_idx, uint8_t atlas_grp, uint8_t light_lvl, int sector) {
    if (g->v_cnt + (uint32_t)nv > g->v_cap) {
        g->v_cap = (g->v_cap + 4096) * 2;
        g->verts = (DoomVert3D *)realloc(g->verts, (size_t)g->v_cap * sizeof(DoomVert3D));
        g->clip_buf = (float (*)[4])realloc(g->clip_buf, (size_t)g->v_cap * sizeof(float[4]));
    }
    if (g->f_cnt + 1 > g->f_cap) {
        g->f_cap = (g->f_cap + 1024) * 2;
        g->faces = (MeshFace *)realloc(g->faces, (size_t)g->f_cap * sizeof(MeshFace));
    }
    uint32_t base = g->v_cnt;
    for (int i = 0; i < nv; i++) g->verts[g->v_cnt++] = v[i];
    g->faces[g->f_cnt++] = (MeshFace){ base, (uint8_t)nv, tex_idx, atlas_grp, light_lvl, sector };
}

static void emit_wall_quad(DoomGame *g, float x1, float y1, float x2, float y2,
                           float z_bot, float z_top, int tex_idx, int xoff, int yoff,
                           int unpeg_bot, int light_255, int sector) {
    if (tex_idx < 0 || z_top <= z_bot + 0.1f) return;
    const WadImage *im = &g->wad.wall_imgs[tex_idx];
    float tw = (im->w > 0) ? (float)im->w : 64.0f;
    float th = (im->h > 0) ? (float)im->h : 128.0f;
    float len = hypotf(x2 - x1, y2 - y1);
    if (len < 0.5f) return;

    /* Fake DOOM classic cardinal wall contrast (+16 E/W, -16 N/S!) */
    int bias = (fabsf(x2 - x1) > fabsf(y2 - y1)) ? 14 : -14;
    uint8_t lb = light_to_bucket(light_255, bias);

    float u0 = (float)xoff / tw;
    float u1 = ((float)xoff + len) / tw;
    float h = z_top - z_bot;
    float v_top, v_bot;
    if (unpeg_bot) {
        v_bot = (float)yoff / th;
        v_top = v_bot - h / th;
    } else {
        v_top = (float)yoff / th;
        v_bot = v_top + h / th;
    }

    /* Convert DOOM (x, y, z) -> Right-Handed OpenGL (wx=x*S, wy=z*S, wz=-y*S), CCW front face! */
    DoomVert3D q[4] = {
        { x1 * NVDOOM_SCALE, z_bot * NVDOOM_SCALE, -y1 * NVDOOM_SCALE, u0, v_bot },
        { x2 * NVDOOM_SCALE, z_bot * NVDOOM_SCALE, -y2 * NVDOOM_SCALE, u1, v_bot },
        { x2 * NVDOOM_SCALE, z_top * NVDOOM_SCALE, -y2 * NVDOOM_SCALE, u1, v_top },
        { x1 * NVDOOM_SCALE, z_top * NVDOOM_SCALE, -y1 * NVDOOM_SCALE, u0, v_top }
    };
    mesh_push_face(g, q, 4, (uint16_t)tex_idx, 0, lb, sector);
}

/* Rebuild 3D level geometry (called on map load & whenever a door/lift moves!) */
static void rebuild_level_mesh(DoomGame *g) {
    DoomWad *w = &g->wad;
    g->v_cnt = 0; g->f_cnt = 0;

    /* 1. All Linedefs -> Upper, Lower, and Solid Middle Wall Quads */
    for (int i = 0; i < w->n_lines; i++) {
        const WadLinedef *ld = &w->lines[i];
        if (ld->right_sd < 0 || ld->right_sd >= w->n_sides) continue;
        WadVert v1 = w->verts[ld->v1], v2 = w->verts[ld->v2];
        const WadSidedef *rs = &w->sides[ld->right_sd];
        int rsec = rs->sector;
        float rf = w->sec_floor[rsec], rc = w->sec_ceil[rsec];
        int rl = w->sec_light[rsec];
        int unpeg_top = (ld->flags & 0x0008) ? 1 : 0;
        int unpeg_bot = (ld->flags & 0x0010) ? 1 : 0;

        if (ld->left_sd < 0 || ld->left_sd >= w->n_sides) {
            /* 1-sided solid wall */
            int mid = w->sd_mid_idx[ld->right_sd];
            if (mid < 0) mid = 0;
            emit_wall_quad(g, (float)v1.x, (float)v1.y, (float)v2.x, (float)v2.y,
                           rf, rc, mid, rs->xoff, rs->yoff, unpeg_bot, rl, rsec);
        } else {
            /* 2-sided portal linedef: upper steps, lower steps, doors! */
            const WadSidedef *ls = &w->sides[ld->left_sd];
            int lsec = ls->sector;
            float lf = w->sec_floor[lsec], lc = w->sec_ceil[lsec];
            int ll = w->sec_light[lsec];
            int both_sky = (w->sec_is_sky_ceil[rsec] && w->sec_is_sky_ceil[lsec]);

            /* Right-facing upper/lower */
            if (!both_sky && rc > lc + 0.1f && w->sd_upper_idx[ld->right_sd] >= 0) {
                emit_wall_quad(g, (float)v1.x, (float)v1.y, (float)v2.x, (float)v2.y,
                               lc, rc, w->sd_upper_idx[ld->right_sd], rs->xoff, rs->yoff, !unpeg_top, rl, rsec);
            }
            if (lf > rf + 0.1f && w->sd_lower_idx[ld->right_sd] >= 0) {
                emit_wall_quad(g, (float)v1.x, (float)v1.y, (float)v2.x, (float)v2.y,
                               rf, lf, w->sd_lower_idx[ld->right_sd], rs->xoff, rs->yoff, unpeg_bot, rl, rsec);
            }
            /* Left-facing upper/lower (swapped v2 -> v1!) */
            if (!both_sky && lc > rc + 0.1f && w->sd_upper_idx[ld->left_sd] >= 0) {
                emit_wall_quad(g, (float)v2.x, (float)v2.y, (float)v1.x, (float)v1.y,
                               rc, lc, w->sd_upper_idx[ld->left_sd], ls->xoff, ls->yoff, !unpeg_top, ll, lsec);
            }
            if (rf > lf + 0.1f && w->sd_lower_idx[ld->left_sd] >= 0) {
                emit_wall_quad(g, (float)v2.x, (float)v2.y, (float)v1.x, (float)v1.y,
                               lf, rf, w->sd_lower_idx[ld->left_sd], ls->xoff, ls->yoff, unpeg_bot, ll, lsec);
            }
        }
    }

    /* 2. All Watertight Convex BSP Subsectors -> Floor & Ceiling Triangles/Quads! */
    for (int si = 0; si < w->n_ss_polys; si++) {
        const SubsectorPoly *sp = &w->ss_polys[si];
        int sec = sp->sector;
        float fh = w->sec_floor[sec], ch = w->sec_ceil[sec];
        uint8_t lb = light_to_bucket(w->sec_light[sec], 0);
        int fi = w->sec_floor_idx[sec];
        int ci = w->sec_ceil_idx[sec];

        /* Fan-decompose into quads (if 4 verts) or triangles */
        if (sp->n_verts == 4) {
            if (fi >= 0) {
                DoomVert3D q[4];
                for (int k = 0; k < 4; k++) {
                    q[k] = (DoomVert3D){ sp->x[k]*NVDOOM_SCALE, fh*NVDOOM_SCALE, -sp->y[k]*NVDOOM_SCALE,
                                         sp->x[k]/64.0f, -sp->y[k]/64.0f };
                }
                mesh_push_face(g, q, 4, (uint16_t)fi, 1, lb, sec);
            }
            if (ci >= 0 && !w->sec_is_sky_ceil[sec]) {
                DoomVert3D q[4];
                for (int k = 0; k < 4; k++) {
                    int r = 3 - k;
                    q[k] = (DoomVert3D){ sp->x[r]*NVDOOM_SCALE, ch*NVDOOM_SCALE, -sp->y[r]*NVDOOM_SCALE,
                                         sp->x[r]/64.0f, -sp->y[r]/64.0f };
                }
                mesh_push_face(g, q, 4, (uint16_t)ci, 1, lb, sec);
            }
        } else {
            for (int k = 1; k + 1 < sp->n_verts; k++) {
                if (fi >= 0) {
                    DoomVert3D t[3] = {
                        { sp->x[0]*NVDOOM_SCALE,   fh*NVDOOM_SCALE, -sp->y[0]*NVDOOM_SCALE,   sp->x[0]/64.0f,   -sp->y[0]/64.0f },
                        { sp->x[k]*NVDOOM_SCALE,   fh*NVDOOM_SCALE, -sp->y[k]*NVDOOM_SCALE,   sp->x[k]/64.0f,   -sp->y[k]/64.0f },
                        { sp->x[k+1]*NVDOOM_SCALE, fh*NVDOOM_SCALE, -sp->y[k+1]*NVDOOM_SCALE, sp->x[k+1]/64.0f, -sp->y[k+1]/64.0f }
                    };
                    mesh_push_face(g, t, 3, (uint16_t)fi, 1, lb, sec);
                }
                if (ci >= 0 && !w->sec_is_sky_ceil[sec]) {
                    DoomVert3D t[3] = {
                        { sp->x[0]*NVDOOM_SCALE,   ch*NVDOOM_SCALE, -sp->y[0]*NVDOOM_SCALE,   sp->x[0]/64.0f,   -sp->y[0]/64.0f },
                        { sp->x[k+1]*NVDOOM_SCALE, ch*NVDOOM_SCALE, -sp->y[k+1]*NVDOOM_SCALE, sp->x[k+1]/64.0f, -sp->y[k+1]/64.0f },
                        { sp->x[k]*NVDOOM_SCALE,   ch*NVDOOM_SCALE, -sp->y[k]*NVDOOM_SCALE,   sp->x[k]/64.0f,   -sp->y[k]/64.0f }
                    };
                    mesh_push_face(g, t, 3, (uint16_t)ci, 1, lb, sec);
                }
            }
        }
    }
    g->mesh_ver++;
    g->mesh_dirty = 0;
}

static void spawn_map_things(DoomGame *g) {
    DoomWad *w = &g->wad;
    g->n_actors = 0;
    g->n_doors = 0;
    g->kills = 0; g->total_monsters = 0;
    memset(g->projs, 0, sizeof(g->projs));
    memset(g->fx, 0, sizeof(g->fx));
    g->has_key[0] = g->has_key[1] = g->has_key[2] = 0;

    for (int i = 0; i < w->n_things; i++) {
        const WadThing *th = &w->things[i];
        /* Skip multiplayer-only things (flag bit 4 = 0x0010) */
        if (th->flags & 0x0010) continue;
        if (th->type == 1) {
            g->px = (float)th->x;
            g->py = (float)th->y;
            int sec = doom_wad_point_sector(w, g->px, g->py);
            g->pz = w->sec_floor[sec];
            g->vz = 0.0f;
            g->yaw = (float)th->angle * (float)(M_PI / 180.0);
            g->pitch = 0.0f;
            continue;
        }
        if (g->n_actors >= NVDOOM_MAX_THINGS) continue;
        Actor a; memset(&a, 0, sizeof(a));
        a.active = 1;
        a.x = (float)th->x; a.y = (float)th->y;
        int sec = doom_wad_point_sector(w, a.x, a.y);
        a.z = w->sec_floor[sec];
        a.radius = 20.0f; a.height = 56.0f;
        a.spr_idle = a.spr_walk = a.spr_atk = a.spr_pain = a.spr_dead = -1;

        switch (th->type) {
            case 3004: /* Zombieman */
                a.kind = ACT_ZOMBIE; a.hp = a.max_hp = 20;
                a.spr_idle = doom_wad_find_sprite(w, "POSSA1");
                a.spr_walk = doom_wad_find_sprite(w, "POSSB1");
                a.spr_atk  = doom_wad_find_sprite(w, "POSSF1");
                a.spr_pain = doom_wad_find_sprite(w, "POSSG0");
                a.spr_dead = doom_wad_find_sprite(w, "POSSL0");
                g->total_monsters++;
                break;
            case 9: /* Shotgun Guy */
                a.kind = ACT_SHOTGUY; a.hp = a.max_hp = 30;
                a.spr_idle = doom_wad_find_sprite(w, "SPOSA1");
                a.spr_walk = doom_wad_find_sprite(w, "SPOSB1");
                a.spr_atk  = doom_wad_find_sprite(w, "SPOSF1");
                a.spr_pain = doom_wad_find_sprite(w, "SPOSG0");
                a.spr_dead = doom_wad_find_sprite(w, "SPOSL0");
                g->total_monsters++;
                break;
            case 3001: /* Imp */
                a.kind = ACT_IMP; a.hp = a.max_hp = 60;
                a.spr_idle = doom_wad_find_sprite(w, "TROOA1");
                a.spr_walk = doom_wad_find_sprite(w, "TROOB1");
                a.spr_atk  = doom_wad_find_sprite(w, "TROOG1");
                a.spr_pain = doom_wad_find_sprite(w, "TROOH0");
                a.spr_dead = doom_wad_find_sprite(w, "TROOM0");
                g->total_monsters++;
                break;
            case 3002: case 58: /* Pinky Demon / Spectre */
                a.kind = ACT_DEMON; a.hp = a.max_hp = 150; a.radius = 28.0f;
                a.spr_idle = doom_wad_find_sprite(w, "SARGA1");
                a.spr_walk = doom_wad_find_sprite(w, "SARGB1");
                a.spr_atk  = doom_wad_find_sprite(w, "SARGG1");
                a.spr_pain = doom_wad_find_sprite(w, "SARGH0");
                a.spr_dead = doom_wad_find_sprite(w, "SARGN0");
                g->total_monsters++;
                break;
            case 3005: /* Cacodemon */
                a.kind = ACT_CACO; a.hp = a.max_hp = 400; a.radius = 30.0f; a.z += 32.0f;
                a.spr_idle = doom_wad_find_sprite(w, "HEADA1");
                a.spr_walk = doom_wad_find_sprite(w, "HEADB1");
                a.spr_atk  = doom_wad_find_sprite(w, "HEADD1");
                a.spr_pain = doom_wad_find_sprite(w, "HEADE0");
                a.spr_dead = doom_wad_find_sprite(w, "HEADL0");
                g->total_monsters++;
                break;
            case 3003: /* Baron of Hell */
                a.kind = ACT_BARON; a.hp = a.max_hp = 1000; a.radius = 24.0f; a.height = 64.0f;
                a.spr_idle = doom_wad_find_sprite(w, "BOSSA1");
                a.spr_walk = doom_wad_find_sprite(w, "BOSSB1");
                a.spr_atk  = doom_wad_find_sprite(w, "BOSSG1");
                a.spr_pain = doom_wad_find_sprite(w, "BOSSH0");
                a.spr_dead = doom_wad_find_sprite(w, "BOSSO0");
                g->total_monsters++;
                break;
            case 2035: /* Explosive Barrel */
                a.kind = ACT_BARREL; a.hp = a.max_hp = 20; a.radius = 12.0f; a.height = 42.0f;
                a.spr_idle = doom_wad_find_sprite(w, "BAR1A0");
                a.spr_walk = doom_wad_find_sprite(w, "BAR1B0");
                a.spr_dead = doom_wad_find_sprite(w, "BEXPC0");
                break;
            case 2014: a.kind = ACT_PK_HEALTH_BONUS; a.height = 18.0f; a.spr_idle = doom_wad_find_sprite(w, "BON1A0"); break;
            case 2015: a.kind = ACT_PK_ARMOR_BONUS;  a.height = 18.0f; a.spr_idle = doom_wad_find_sprite(w, "BON2A0"); break;
            case 2011: a.kind = ACT_PK_STIM;         a.height = 18.0f; a.spr_idle = doom_wad_find_sprite(w, "STIMA0"); break;
            case 2012: a.kind = ACT_PK_MEDI;         a.height = 24.0f; a.spr_idle = doom_wad_find_sprite(w, "MEDIA0"); break;
            case 2018: a.kind = ACT_PK_ARMOR_GREEN;  a.height = 26.0f; a.spr_idle = doom_wad_find_sprite(w, "ARM1A0"); break;
            case 2019: a.kind = ACT_PK_ARMOR_BLUE;   a.height = 26.0f; a.spr_idle = doom_wad_find_sprite(w, "ARM2A0"); break;
            case 2007: a.kind = ACT_PK_CLIP;         a.height = 16.0f; a.spr_idle = doom_wad_find_sprite(w, "CLIPA0"); break;
            case 2048: a.kind = ACT_PK_AMMO_BOX;     a.height = 20.0f; a.spr_idle = doom_wad_find_sprite(w, "AMMOA0"); break;
            case 2008: a.kind = ACT_PK_SHELLS;       a.height = 16.0f; a.spr_idle = doom_wad_find_sprite(w, "SHELA0"); break;
            case 2049: a.kind = ACT_PK_SHELL_BOX;    a.height = 20.0f; a.spr_idle = doom_wad_find_sprite(w, "SBOXA0"); break;
            case 2001: a.kind = ACT_PK_SHOTGUN;      a.height = 20.0f; a.spr_idle = doom_wad_find_sprite(w, "SHOTA0"); break;
            case 2002: a.kind = ACT_PK_CHAINGUN;     a.height = 22.0f; a.spr_idle = doom_wad_find_sprite(w, "MGUNA0"); break;
            case 5:    a.kind = ACT_PK_KEY_BLUE;     a.height = 20.0f; a.spr_idle = doom_wad_find_sprite(w, "BKEYA0"); break;
            case 6:    a.kind = ACT_PK_KEY_YELLOW;   a.height = 20.0f; a.spr_idle = doom_wad_find_sprite(w, "YKEYA0"); break;
            case 13:   a.kind = ACT_PK_KEY_RED;      a.height = 20.0f; a.spr_idle = doom_wad_find_sprite(w, "RKEYA0"); break;
            case 2028: a.kind = ACT_PROP; a.height = 48.0f; a.radius = 12.0f; a.spr_idle = doom_wad_find_sprite(w, "COLUA0"); break;
            case 34: case 35: a.kind = ACT_PROP; a.height = 36.0f; a.radius = 12.0f; a.spr_idle = doom_wad_find_sprite(w, "CANDA0"); break;
            case 10: case 12: case 15: case 24: a.kind = ACT_PROP; a.height = 18.0f; a.spr_idle = doom_wad_find_sprite(w, "POL5A0"); break;
            default: a.active = 0; break;
        }
        if (a.active && a.spr_idle >= 0) g->actors[g->n_actors++] = a;
    }
}

int doom_game_load_map(DoomGame *g, const char *map_name) {
    if (!doom_wad_load_map(&g->wad, map_name)) return 0;
    spawn_map_things(g);
    rebuild_level_mesh(g);
    doom_vpu_upload_level(g->vpu, &g->wad);
    char buf[96];
    snprintf(buf, sizeof(buf), "LOADED %s (1080p NVENC+NVDEC ONLY)", g->wad.map_name);
    set_msg(g, buf);
    return 1;
}

DoomGame *doom_game_create(const char *wad_path, const char *start_map, void *libcuda, CUcontext cu_ctx) {
    DoomGame *g = (DoomGame *)calloc(1, sizeof(DoomGame));
    if (!g) return NULL;
    if (!doom_wad_open(&g->wad, wad_path)) { free(g); return NULL; }
    g->vs  = doom_vs_create(libcuda, cu_ctx);
    g->vpu = doom_vpu_create(libcuda, cu_ctx);
    if (!g->vs || !g->vpu) { doom_game_destroy(g); return NULL; }

    g->health = 100; g->armor = 0; g->ammo = 50;
    g->weapon = 1; /* Pistol */
    g->has_weapon[0] = 1; g->has_weapon[1] = 1; g->has_weapon[2] = 0; g->has_weapon[3] = 0;
    if (!doom_game_load_map(g, start_map ? start_map : "E1M1")) { doom_game_destroy(g); return NULL; }
    return g;
}

void doom_game_destroy(DoomGame *g) {
    if (!g) return;
    doom_vs_destroy(g->vs);
    doom_vpu_destroy(g->vpu);
    doom_wad_close(&g->wad);
    free(g->verts); free(g->clip_buf); free(g->faces);
    free(g);
}

void doom_game_next_map(DoomGame *g, int delta) {
    int ep = g->wad.episode, ms = g->wad.mission + delta;
    if (ms < 1) { ms = 9; ep--; if (ep < 1) ep = 4; }
    if (ms > 9) { ms = 1; ep++; if (ep > 4) ep = 1; }
    char nm[16]; snprintf(nm, sizeof(nm), "E%dM%d", ep, ms);
    doom_game_load_map(g, nm);
}

void doom_game_look(DoomGame *g, float dyaw, float dpitch) {
    g->yaw -= dyaw;
    g->pitch += dpitch;
    if (g->pitch > 0.55f)  g->pitch = 0.55f;
    if (g->pitch < -0.55f) g->pitch = -0.55f;
}

void doom_game_select_weapon(DoomGame *g, int slot) {
    if (slot >= 0 && slot < 4 && g->has_weapon[slot]) g->weapon = slot;
}

void doom_game_toggle_god(DoomGame *g) {
    g->god_mode = !g->god_mode;
    set_msg(g, g->god_mode ? "DEGREELESSNESS MODE ON" : "DEGREELESSNESS MODE OFF");
}

void doom_game_set_sabotage(DoomGame *g, int sab_enc, int sab_dec) {
    doom_vs_set_sabotage(g->vs, sab_enc);
    doom_vpu_set_sabotage(g->vpu, sab_dec);
}

void doom_game_get_sabotage(const DoomGame *g, int *sab_enc, int *sab_dec) {
    if (sab_enc) *sab_enc = doom_vs_get_sabotage(g->vs);
    if (sab_dec) *sab_dec = doom_vpu_get_sabotage(g->vpu);
}

const char *doom_game_map_name(const DoomGame *g) { return g->wad.map_name; }

/* --- 2D Line-Segment / Circle Collision & Line-of-Sight --- */
static float dist_pt_seg(float px, float py, float x1, float y1, float x2, float y2, float *nx, float *ny) {
    float dx = x2 - x1, dy = y2 - y1;
    float l2 = dx * dx + dy * dy;
    float t = (l2 > 1e-4f) ? (((px - x1) * dx + (py - y1) * dy) / l2) : 0.0f;
    if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
    float cx = x1 + t * dx, cy = y1 + t * dy;
    float rx = px - cx, ry = py - cy;
    float d = hypotf(rx, ry);
    if (nx && ny) {
        if (d > 1e-4f) { *nx = rx / d; *ny = ry / d; }
        else           { *nx = 0.0f;   *ny = 0.0f; }
    }
    return d;
}

static int line_blocks_move(const DoomWad *w, const WadLinedef *ld, float cur_z, float actor_h) {
    if (ld->left_sd < 0 || (ld->flags & 0x0001)) return 1; /* 1-sided or impassable */
    int s0 = w->sides[ld->right_sd].sector, s1 = w->sides[ld->left_sd].sector;
    float f0 = w->sec_floor[s0], c0 = w->sec_ceil[s0];
    float f1 = w->sec_floor[s1], c1 = w->sec_ceil[s1];
    float max_f = (f0 > f1) ? f0 : f1;
    float min_c = (c0 < c1) ? c0 : c1;
    if (min_c - max_f < actor_h) return 1;
    if (max_f > cur_z + 24.0f)   return 1; /* Step too high */
    return 0;
}

static void slide_move(const DoomWad *w, float *x, float *y, float cur_z, float radius, float actor_h) {
    for (int iter = 0; iter < 3; iter++) {
        for (int i = 0; i < w->n_lines; i++) {
            const WadLinedef *ld = &w->lines[i];
            if (!line_blocks_move(w, ld, cur_z, actor_h)) continue;
            WadVert v1 = w->verts[ld->v1], v2 = w->verts[ld->v2];
            float nx, ny;
            float d = dist_pt_seg(*x, *y, (float)v1.x, (float)v1.y, (float)v2.x, (float)v2.y, &nx, &ny);
            if (d < radius) {
                float push = radius - d + 0.1f;
                *x += nx * push;
                *y += ny * push;
            }
        }
    }
}

static int seg_intersect_2d(float ax, float ay, float bx, float by,
                            float cx, float cy, float dx, float dy, float *out_t) {
    float r_x = bx - ax, r_y = by - ay;
    float s_x = dx - cx, s_y = dy - cy;
    float denom = r_x * s_y - r_y * s_x;
    if (fabsf(denom) < 1e-5f) return 0;
    float t = ((cx - ax) * s_y - (cy - ay) * s_x) / denom;
    float u = ((cx - ax) * r_y - (cy - ay) * r_x) / denom;
    if (t >= 0.0f && t <= 1.0f && u >= 0.0f && u <= 1.0f) {
        if (out_t) *out_t = t;
        return 1;
    }
    return 0;
}

static int has_los(const DoomWad *w, float x0, float y0, float x1, float y1) {
    for (int i = 0; i < w->n_lines; i++) {
        const WadLinedef *ld = &w->lines[i];
        int blocks = (ld->left_sd < 0);
        if (!blocks) {
            int s0 = w->sides[ld->right_sd].sector, s1 = w->sides[ld->left_sd].sector;
            float max_f = (w->sec_floor[s0] > w->sec_floor[s1]) ? w->sec_floor[s0] : w->sec_floor[s1];
            float min_c = (w->sec_ceil[s0]  < w->sec_ceil[s1])  ? w->sec_ceil[s0]  : w->sec_ceil[s1];
            if (min_c <= max_f + 4.0f) blocks = 1;
        }
        if (!blocks) continue;
        WadVert v1 = w->verts[ld->v1], v2 = w->verts[ld->v2];
        if (seg_intersect_2d(x0, y0, x1, y1, (float)v1.x, (float)v1.y, (float)v2.x, (float)v2.y, NULL)) return 0;
    }
    return 1;
}

static void spawn_fx(DoomGame *g, float x, float y, float z, const char *spr_name, float life) {
    int sp = doom_wad_find_sprite(&g->wad, spr_name);
    if (sp < 0) return;
    for (int i = 0; i < NVDOOM_MAX_FX; i++) {
        if (!g->fx[i].active) {
            g->fx[i] = (TempFx){ 1, x, y, z, life, sp };
            return;
        }
    }
}

static void open_door_sector(DoomGame *g, int sec, int stay_open) {
    DoomWad *w = &g->wad;
    if (sec < 0 || sec >= w->n_secs) return;
    for (int i = 0; i < g->n_doors; i++) {
        if (g->doors[i].active && g->doors[i].sector == sec) {
            g->doors[i].state = 1;
            return;
        }
    }
    /* Compute lowest adjacent sector ceiling - 4 (authentic DOOM door rule!) */
    float target = 1e9f;
    for (int i = 0; i < w->n_lines; i++) {
        const WadLinedef *ld = &w->lines[i];
        if (ld->right_sd < 0 || ld->left_sd < 0) continue;
        int s0 = w->sides[ld->right_sd].sector, s1 = w->sides[ld->left_sd].sector;
        if (s0 == sec && s1 != sec && w->sec_orig_ceil[s1] < target) target = w->sec_orig_ceil[s1];
        if (s1 == sec && s0 != sec && w->sec_orig_ceil[s0] < target) target = w->sec_orig_ceil[s0];
    }
    if (target > 1e8f) target = w->sec_floor[sec] + 96.0f;
    target -= 4.0f;
    if (target <= w->sec_floor[sec] + 16.0f) target = w->sec_floor[sec] + 96.0f;

    if (g->n_doors < NVDOOM_MAX_DOORS) {
        g->doors[g->n_doors++] = (DoorAnim){ 1, sec, 1, target, w->sec_floor[sec], 4.0f, stay_open };
    }
}

static void try_use_action(DoomGame *g) {
    DoomWad *w = &g->wad;
    float fx = cosf(g->yaw), fy = sinf(g->yaw);
    float x1 = g->px + fx * 80.0f, y1 = g->py + fy * 80.0f;
    float best_t = 2.0f; int best_ld = -1;
    for (int i = 0; i < w->n_lines; i++) {
        const WadLinedef *ld = &w->lines[i];
        WadVert v1 = w->verts[ld->v1], v2 = w->verts[ld->v2];
        float t = 0.0f;
        if (seg_intersect_2d(g->px, g->py, x1, y1, (float)v1.x, (float)v1.y, (float)v2.x, (float)v2.y, &t)) {
            if (t < best_t) { best_t = t; best_ld = i; }
        }
    }
    if (best_ld < 0) return;
    const WadLinedef *ld = &w->lines[best_ld];
    int sp = ld->special;
    /* Exit switch! */
    if (sp == 11 || sp == 51) {
        set_msg(g, "LEVEL COMPLETE! ADVANCING TO NEXT MAP...");
        doom_game_next_map(g, +1);
        return;
    }
    /* Keycard doors */
    if ((sp == 26 || sp == 32) && !g->has_key[0]) { set_msg(g, "YOU NEED A BLUE KEY TO OPEN THIS DOOR"); return; }
    if ((sp == 27 || sp == 34) && !g->has_key[1]) { set_msg(g, "YOU NEED A YELLOW KEY TO OPEN THIS DOOR"); return; }
    if ((sp == 28 || sp == 33) && !g->has_key[2]) { set_msg(g, "YOU NEED A RED KEY TO OPEN THIS DOOR"); return; }

    /* Local door on backside sector (special 1, 26..34, 117, 118, OR any closed 2-sided sector!) */
    if (ld->left_sd >= 0) {
        int s_back = w->sides[ld->left_sd].sector;
        if (sp == 1 || sp == 26 || sp == 27 || sp == 28 || sp == 31 || sp == 32 || sp == 33 || sp == 34 ||
            sp == 117 || sp == 118 || (w->sec_ceil[s_back] <= w->sec_floor[s_back] + 8.0f)) {
            open_door_sector(g, s_back, (sp == 31 || sp == 32 || sp == 33 || sp == 34));
            return;
        }
    }
    /* Tagged switch/door/lift */
    if (ld->tag > 0) {
        int hit = 0;
        for (int s = 0; s < w->n_secs; s++) {
            if (w->secs[s].tag == ld->tag) {
                open_door_sector(g, s, 1);
                hit = 1;
            }
        }
        if (hit) set_msg(g, "SWITCH ACTIVATED!");
    }
}

static void damage_player(DoomGame *g, int dmg) {
    if (g->god_mode || g->health <= 0) return;
    int abs_dmg = (g->armor > 0) ? (dmg / 2) : 0;
    if (abs_dmg > g->armor) abs_dmg = g->armor;
    g->armor -= abs_dmg;
    g->health -= (dmg - abs_dmg);
    g->pain_flash = 1.0f;
    if (g->health <= 0) {
        g->health = 0;
        set_msg(g, "YOU DIED! PRESS F5/F6 TO RESTART MAP");
    }
}

static void damage_actor(DoomGame *g, int idx, int dmg) {
    Actor *a = &g->actors[idx];
    if (!a->active || a->state == AS_DEAD || a->state == AS_EXPLODE) return;
    a->hp -= dmg;
    spawn_fx(g, a->x, a->y, a->z + a->height * 0.55f, (a->kind == ACT_BARREL) ? "PUFFA0" : "BLUDA0", 0.22f);
    if (a->hp <= 0) {
        if (a->kind == ACT_BARREL) {
            a->state = AS_EXPLODE; a->state_t = 0.45f;
            /* Barrel splash damage to nearby actors & player! */
            for (int j = 0; j < g->n_actors; j++) {
                if (j == idx || !g->actors[j].active || g->actors[j].state == AS_DEAD) continue;
                float d = hypotf(g->actors[j].x - a->x, g->actors[j].y - a->y);
                if (d < 128.0f) damage_actor(g, j, (int)((128.0f - d) * 0.9f));
            }
            float dp = hypotf(g->px - a->x, g->py - a->y);
            if (dp < 128.0f) damage_player(g, (int)((128.0f - dp) * 0.4f));
        } else {
            a->state = AS_DEAD; a->hp = 0;
            g->kills++;
        }
    } else {
        a->state = AS_PAIN; a->state_t = 0.20f;
    }
}

static void fire_hitscan_ray(DoomGame *g, float spread_rad, int dmg, float max_dist) {
    float ang = g->yaw + spread_rad;
    float dx = cosf(ang), dy = sinf(ang);
    float best_t = max_dist;
    int hit_actor = -1;

    /* 1. Wall clip distance */
    for (int i = 0; i < g->wad.n_lines; i++) {
        const WadLinedef *ld = &g->wad.lines[i];
        int blocks = (ld->left_sd < 0);
        if (!blocks) {
            int s0 = g->wad.sides[ld->right_sd].sector, s1 = g->wad.sides[ld->left_sd].sector;
            float max_f = (g->wad.sec_floor[s0] > g->wad.sec_floor[s1]) ? g->wad.sec_floor[s0] : g->wad.sec_floor[s1];
            float min_c = (g->wad.sec_ceil[s0]  < g->wad.sec_ceil[s1])  ? g->wad.sec_ceil[s0]  : g->wad.sec_ceil[s1];
            if (min_c <= max_f + 4.0f) blocks = 1;
        }
        if (!blocks) continue;
        WadVert v1 = g->wad.verts[ld->v1], v2 = g->wad.verts[ld->v2];
        float t = 0.0f;
        if (seg_intersect_2d(g->px, g->py, g->px + dx * max_dist, g->py + dy * max_dist,
                             (float)v1.x, (float)v1.y, (float)v2.x, (float)v2.y, &t)) {
            if (t * max_dist < best_t) best_t = t * max_dist;
        }
    }
    /* 2. Actor hit test */
    for (int i = 0; i < g->n_actors; i++) {
        Actor *a = &g->actors[i];
        if (!a->active || a->state == AS_DEAD || a->state == AS_EXPLODE) continue;
        if (a->kind < ACT_ZOMBIE || a->kind > ACT_BARREL) continue;
        float vx = a->x - g->px, vy = a->y - g->py;
        float along = vx * dx + vy * dy;
        if (along < 4.0f || along >= best_t) continue;
        float perp = fabsf(vx * (-dy) + vy * dx);
        if (perp <= a->radius + 6.0f) {
            best_t = along;
            hit_actor = i;
        }
    }
    if (hit_actor >= 0) {
        damage_actor(g, hit_actor, dmg);
    } else if (best_t < max_dist - 1.0f) {
        spawn_fx(g, g->px + dx * (best_t - 6.0f), g->py + dy * (best_t - 6.0f), g->pz + 36.0f, "PUFFA0", 0.25f);
    }
}

static void player_fire_weapon(DoomGame *g) {
    if (g->fire_cd > 0.0f || g->health <= 0) return;
    if (g->weapon != 0 && g->ammo <= 0) { g->weapon = 0; }
    static uint32_t rng = 0x1337C0DEu;
    #define FRAND() ((float)((rng = rng * 1664525u + 1013904223u) >> 8) * (1.0f / 16777216.0f) - 0.5f)
    if (g->weapon == 0) { /* Fist */
        g->fire_cd = 0.38f; g->muzzle_t = 0.16f;
        fire_hitscan_ray(g, 0.0f, 18, 72.0f);
    } else if (g->weapon == 1) { /* Pistol */
        g->ammo--; g->fire_cd = 0.32f; g->muzzle_t = 0.10f;
        fire_hitscan_ray(g, FRAND() * 0.03f, 14, 1600.0f);
    } else if (g->weapon == 2) { /* Shotgun (7 pellets!) */
        g->ammo--; g->fire_cd = 0.78f; g->muzzle_t = 0.14f;
        for (int p = 0; p < 7; p++) fire_hitscan_ray(g, FRAND() * 0.11f, 10, 1400.0f);
    } else if (g->weapon == 3) { /* Chaingun */
        g->ammo--; g->fire_cd = 0.11f; g->muzzle_t = 0.08f;
        fire_hitscan_ray(g, FRAND() * 0.055f, 12, 1600.0f);
    }
    /* Wake nearby monsters with gunshot noise! */
    for (int i = 0; i < g->n_actors; i++) {
        Actor *a = &g->actors[i];
        if (a->active && a->state == AS_IDLE && a->kind >= ACT_ZOMBIE && a->kind <= ACT_BARON) {
            if (hypotf(a->x - g->px, a->y - g->py) < 900.0f) a->state = AS_CHASE;
        }
    }
    #undef FRAND
}

void doom_game_update(DoomGame *g, float dt, int move_f, int move_r, int run, int fire, int use_btn) {
    if (dt > 0.05f) dt = 0.05f;
    g->anim_t += dt;
    if (g->fire_cd > 0.0f) g->fire_cd -= dt;
    if (g->muzzle_t > 0.0f) g->muzzle_t -= dt;
    if (g->pain_flash > 0.0f) { g->pain_flash -= dt * 2.4f; if (g->pain_flash < 0.0f) g->pain_flash = 0.0f; }
    if (g->bonus_flash > 0.0f) { g->bonus_flash -= dt * 3.0f; if (g->bonus_flash < 0.0f) g->bonus_flash = 0.0f; }
    if (g->msg_t > 0.0f) { g->msg_t -= dt; if (g->msg_t <= 0.0f) g->msg[0] = '\0'; }

    if (g->health > 0) {
        float speed = run ? 360.0f : 230.0f;
        float fx = cosf(g->yaw), fy = sinf(g->yaw);
        float rx = sinf(g->yaw), ry = -cosf(g->yaw);
        float vx = fx * (float)move_f + rx * (float)move_r;
        float vy = fy * (float)move_f + ry * (float)move_r;
        float vl = hypotf(vx, vy);
        if (vl > 1e-4f) {
            vx = (vx / vl) * speed; vy = (vy / vl) * speed;
            g->bob_phase += dt * (run ? 11.5f : 8.5f);
            g->bob_amp += (1.0f - g->bob_amp) * (dt * 10.0f);
        } else {
            g->bob_amp *= (1.0f - dt * 8.0f);
            if (g->bob_amp < 0.01f) g->bob_amp = 0.0f;
        }
        g->px += vx * dt;
        g->py += vy * dt;
        slide_move(&g->wad, &g->px, &g->py, g->pz, 16.0f, 52.0f);

        int sec = doom_wad_point_sector(&g->wad, g->px, g->py);
        float floor_h = g->wad.sec_floor[sec];
        if (g->pz < floor_h) {
            g->pz += (floor_h - g->pz) * (dt * 18.0f);
            if (floor_h - g->pz < 0.5f) g->pz = floor_h;
            g->vz = 0.0f;
        } else if (g->pz > floor_h) {
            g->vz -= 900.0f * dt;
            g->pz += g->vz * dt;
            if (g->pz < floor_h) { g->pz = floor_h; g->vz = 0.0f; }
        }
        /* Nukage floor damage (sector special 5, 7, 16) */
        int spc = g->wad.secs[sec].special;
        if (spc == 5 || spc == 7 || spc == 16) {
            g->nukage_t += dt;
            if (g->nukage_t > 1.0f) { g->nukage_t = 0.0f; damage_player(g, 5); }
        } else g->nukage_t = 0.0f;

        if (use_btn) try_use_action(g);
        if (fire)    player_fire_weapon(g);
    }

    /* Update Doors */
    for (int i = 0; i < g->n_doors; i++) {
        DoorAnim *d = &g->doors[i];
        if (!d->active) continue;
        float *ch = &g->wad.sec_ceil[d->sector];
        if (d->state == 1) {
            *ch += 120.0f * dt;
            if (*ch >= d->target_ceil) { *ch = d->target_ceil; d->state = d->stay_open ? 0 : 2; d->hold_t = 4.0f; }
            g->mesh_dirty = 1;
        } else if (d->state == 2) {
            d->hold_t -= dt;
            if (d->hold_t <= 0.0f) d->state = 3;
        } else if (d->state == 3) {
            *ch -= 100.0f * dt;
            if (*ch <= d->closed_ceil) { *ch = d->closed_ceil; d->active = 0; }
            g->mesh_dirty = 1;
        }
    }
    if (g->mesh_dirty) rebuild_level_mesh(g);

    /* Update Actors (Pickups + Monster AI + Exploding Barrels) */
    for (int i = 0; i < g->n_actors; i++) {
        Actor *a = &g->actors[i];
        if (!a->active) continue;
        a->anim_t += dt;
        float dx = g->px - a->x, dy = g->py - a->y;
        float dist = hypotf(dx, dy);

        /* Pickups */
        if (a->kind >= ACT_PK_HEALTH_BONUS && a->kind <= ACT_PK_KEY_RED) {
            if (dist < 32.0f && g->health > 0) {
                int took = 1;
                switch (a->kind) {
                    case ACT_PK_HEALTH_BONUS: g->health = (g->health < 200) ? g->health + 1 : 200; set_msg(g, "PICKED UP A HEALTH BONUS"); break;
                    case ACT_PK_ARMOR_BONUS:  g->armor  = (g->armor  < 200) ? g->armor  + 1 : 200; set_msg(g, "PICKED UP AN ARMOR BONUS"); break;
                    case ACT_PK_STIM:         if (g->health < 100) { g->health = (g->health + 10 > 100) ? 100 : g->health + 10; set_msg(g, "PICKED UP A STIMPACK"); } else took = 0; break;
                    case ACT_PK_MEDI:         if (g->health < 100) { g->health = (g->health + 25 > 100) ? 100 : g->health + 25; set_msg(g, "PICKED UP A MEDIKIT"); } else took = 0; break;
                    case ACT_PK_ARMOR_GREEN:  if (g->armor < 100) { g->armor = 100; set_msg(g, "PICKED UP THE ARMOR"); } else took = 0; break;
                    case ACT_PK_ARMOR_BLUE:   if (g->armor < 200) { g->armor = 200; set_msg(g, "PICKED UP THE MEGAARMOR!"); } else took = 0; break;
                    case ACT_PK_CLIP:         g->ammo += 10; set_msg(g, "PICKED UP A CLIP"); break;
                    case ACT_PK_AMMO_BOX:     g->ammo += 50; set_msg(g, "PICKED UP A BOX OF BULLETS"); break;
                    case ACT_PK_SHELLS:       g->ammo += 4;  set_msg(g, "PICKED UP 4 SHOTGUN SHELLS"); break;
                    case ACT_PK_SHELL_BOX:    g->ammo += 20; set_msg(g, "PICKED UP A BOX OF SHELLS"); break;
                    case ACT_PK_SHOTGUN:      g->has_weapon[2] = 1; g->weapon = 2; g->ammo += 8;  set_msg(g, "YOU GOT THE SHOTGUN!"); break;
                    case ACT_PK_CHAINGUN:     g->has_weapon[3] = 1; g->weapon = 3; g->ammo += 20; set_msg(g, "YOU GOT THE CHAINGUN!"); break;
                    case ACT_PK_KEY_BLUE:     g->has_key[0] = 1; set_msg(g, "PICKED UP A BLUE KEYCARD"); break;
                    case ACT_PK_KEY_YELLOW:   g->has_key[1] = 1; set_msg(g, "PICKED UP A YELLOW KEYCARD"); break;
                    case ACT_PK_KEY_RED:      g->has_key[2] = 1; set_msg(g, "PICKED UP A RED KEYCARD"); break;
                    default: took = 0; break;
                }
                if (took) { a->active = 0; g->bonus_flash = 0.8f; }
            }
            continue;
        }
        if (a->state == AS_EXPLODE) {
            a->state_t -= dt;
            if (a->state_t <= 0.0f) a->active = 0;
            continue;
        }
        if (a->state == AS_DEAD || a->kind < ACT_ZOMBIE || a->kind > ACT_BARON) continue;

        if (a->atk_cd > 0.0f) a->atk_cd -= dt;
        if (a->state == AS_PAIN || a->state == AS_ATTACK) {
            a->state_t -= dt;
            if (a->state_t <= 0.0f) a->state = AS_CHASE;
            continue;
        }
        if (a->state == AS_IDLE) {
            if (dist < 720.0f && has_los(&g->wad, a->x, a->y, g->px, g->py)) a->state = AS_CHASE;
            continue;
        }
        /* AS_CHASE */
        if (dist > a->radius + 26.0f) {
            float mspd = (a->kind == ACT_DEMON) ? 140.0f : 72.0f;
            a->x += (dx / dist) * mspd * dt;
            a->y += (dy / dist) * mspd * dt;
            slide_move(&g->wad, &a->x, &a->y, a->z, a->radius, a->height);
            int asec = doom_wad_point_sector(&g->wad, a->x, a->y);
            if (a->kind != ACT_CACO) a->z = g->wad.sec_floor[asec];
        }
        if (a->atk_cd <= 0.0f && dist < 850.0f && has_los(&g->wad, a->x, a->y, g->px, g->py)) {
            if (a->kind == ACT_DEMON && dist > 64.0f) continue;
            a->state = AS_ATTACK; a->state_t = 0.30f;
            a->atk_cd = (a->kind == ACT_ZOMBIE) ? 1.4f : ((a->kind == ACT_SHOTGUY) ? 1.7f : 1.5f);
            if (a->kind == ACT_IMP || a->kind == ACT_CACO || a->kind == ACT_BARON) {
                /* Launch flying Imp Fireball! */
                for (int p = 0; p < NVDOOM_MAX_PROJ; p++) {
                    if (!g->projs[p].active) {
                        float sp = 340.0f;
                        float dz = (g->pz + 32.0f) - (a->z + 32.0f);
                        float d3 = sqrtf(dx * dx + dy * dy + dz * dz);
                        if (d3 < 1.0f) d3 = 1.0f;
                        g->projs[p] = (Projectile){
                            1, a->x, a->y, a->z + 34.0f,
                            (dx / d3) * sp, (dy / d3) * sp, (dz / d3) * sp,
                            4.0f, 0, (a->kind == ACT_BARON) ? 20 : 10,
                            doom_wad_find_sprite(&g->wad, "BAL1A0"),
                            doom_wad_find_sprite(&g->wad, "BAL1C0")
                        };
                        break;
                    }
                }
            } else {
                /* Hitscan / melee monster attack */
                int mdmg = (a->kind == ACT_SHOTGUY) ? 11 : ((a->kind == ACT_DEMON) ? 14 : 6);
                if (dist < 420.0f || (a->kind == ACT_DEMON && dist < 68.0f)) damage_player(g, mdmg);
            }
        }
    }

    /* Update Flying Projectiles */
    for (int i = 0; i < NVDOOM_MAX_PROJ; i++) {
        Projectile *p = &g->projs[i];
        if (!p->active) continue;
        p->life -= dt;
        if (p->life <= 0.0f) { p->active = 0; continue; }
        float nx = p->x + p->vx * dt, ny = p->y + p->vy * dt, nz = p->z + p->vz * dt;
        if (!has_los(&g->wad, p->x, p->y, nx, ny)) {
            spawn_fx(g, p->x, p->y, p->z, "PUFFA0", 0.25f);
            p->active = 0; continue;
        }
        p->x = nx; p->y = ny; p->z = nz;
        if (!p->from_player && hypotf(p->x - g->px, p->y - g->py) < 22.0f) {
            damage_player(g, p->dmg);
            p->active = 0;
        }
    }
    /* Update Temp FX */
    for (int i = 0; i < NVDOOM_MAX_FX; i++) {
        if (g->fx[i].active) { g->fx[i].life -= dt; if (g->fx[i].life <= 0.0f) g->fx[i].active = 0; }
    }
}

/* --- 3D Projection & Clipping -> 1080p NVDEC VPU Primitives & Sprites --- */
typedef struct { float cx, cy, cz, cw, u, v; } ClipV;

static int clip_poly_near(const ClipV *in, int n_in, ClipV *out) {
    const float W_MIN = 0.12f;
    int n_out = 0;
    for (int i = 0; i < n_in; i++) {
        const ClipV *a = &in[i], *b = &in[(i + 1) % n_in];
        int ina = (a->cw >= W_MIN), inb = (b->cw >= W_MIN);
        if (ina && n_out < 6) out[n_out++] = *a;
        if (ina != inb && n_out < 6) {
            float t = (W_MIN - a->cw) / (b->cw - a->cw);
            out[n_out++] = (ClipV){
                a->cx + t*(b->cx - a->cx), a->cy + t*(b->cy - a->cy),
                a->cz + t*(b->cz - a->cz), W_MIN,
                a->u  + t*(b->u  - a->u),  a->v  + t*(b->v  - a->v)
            };
        }
    }
    return n_out;
}

static float doom_log_depth(float z_eye) {
    if (z_eye < 0.12f) z_eye = 0.12f;
    if (z_eye > 120.0f) z_eye = 120.0f;
    return 8.0f + 224.0f * (logf(z_eye / 0.12f) / 6.907755f);
}

static void push_vpu_poly(DoomGame *g, uint32_t *n_prims, const ClipV *cv, int nv,
                          uint16_t tex_idx, uint8_t atlas_grp, uint8_t light_lvl) {
    if (*n_prims >= NVDOOM_MAX_PRIMS || nv < 3 || nv > 4) return;
    float sx[4], sy[4], iw[4], zd[4], uu[4], vv[4];
    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
    float zavg = 0.0f;
    for (int k = 0; k < nv; k++) {
        iw[k] = 1.0f / cv[k].cw;
        sx[k] = (cv[k].cx * iw[k] * 0.5f + 0.5f) * (float)NVDOOM_W;
        sy[k] = (0.5f - cv[k].cy * iw[k] * 0.5f) * (float)NVDOOM_H;
        zd[k] = doom_log_depth(cv[k].cw);
        uu[k] = cv[k].u; vv[k] = cv[k].v;
        if (sx[k] < minx) minx = sx[k];
        if (sx[k] > maxx) maxx = sx[k];
        if (sy[k] < miny) miny = sy[k];
        if (sy[k] > maxy) maxy = sy[k];
        zavg += cv[k].cw;
    }
    zavg /= (float)nv;

    float area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
    if (area >= -1.0f) return; /* Back-face culled! */
    if (maxx < 0.0f || minx >= (float)NVDOOM_W || maxy < 0.0f || miny >= 896.0f) return;
    if ((maxx - minx) < 1.5f || (maxy - miny) < 1.5f) return;

    DoomPrim *pr = &g->prims[*n_prims];
    pr->n_edges = nv;
    for (int e = 0; e < nv; e++) {
        int a = e, b = (e + 1) % nv;
        float A = -(sy[b] - sy[a]), B = (sx[b] - sx[a]);
        float len = hypotf(A, B);
        if (len < 1e-4f) return;
        A /= len; B /= len;
        pr->ea[e] = A; pr->eb[e] = B; pr->ec[e] = -(A * sx[a] + B * sy[a]);
    }
    float invA = 1.0f / area;
    pr->za = ((sy[1] - sy[2]) * zd[0] + (sy[2] - sy[0]) * zd[1] + (sy[0] - sy[1]) * zd[2]) * invA;
    pr->zb = ((sx[2] - sx[1]) * zd[0] + (sx[0] - sx[2]) * zd[1] + (sx[1] - sx[0]) * zd[2]) * invA;
    pr->zc = zd[0] - pr->za * sx[0] - pr->zb * sy[0];

    pr->x0 = sx[0]; pr->y0 = sy[0]; pr->iw0 = iw[0]; pr->u0w = uu[0] * iw[0]; pr->v0w = vv[0] * iw[0];
    pr->x1 = sx[1]; pr->y1 = sy[1]; pr->iw1 = iw[1]; pr->u1w = uu[1] * iw[1]; pr->v1w = vv[1] * iw[1];
    pr->x2 = sx[2]; pr->y2 = sy[2]; pr->iw2 = iw[2]; pr->u2w = uu[2] * iw[2]; pr->v2w = vv[2] * iw[2];
    pr->invA = invA;
    float dw0x = -(pr->y2 - pr->y1) * invA, dw0y = (pr->x2 - pr->x1) * invA;
    float dw1x = -(pr->y0 - pr->y2) * invA, dw1y = (pr->x0 - pr->x2) * invA;
    float dw2x = -(pr->y1 - pr->y0) * invA, dw2y = (pr->x1 - pr->x0) * invA;
    pr->diwx = dw0x*pr->iw0 + dw1x*pr->iw1 + dw2x*pr->iw2;
    pr->diwy = dw0y*pr->iw0 + dw1y*pr->iw1 + dw2y*pr->iw2;
    pr->duwx = dw0x*pr->u0w + dw1x*pr->u1w + dw2x*pr->u2w;
    pr->duwy = dw0y*pr->u0w + dw1y*pr->u1w + dw2y*pr->u2w;
    pr->dvwx = dw0x*pr->v0w + dw1x*pr->v1w + dw2x*pr->v2w;
    pr->dvwy = dw0y*pr->v0w + dw1y*pr->v1w + dw2y*pr->v2w;

    pr->min_tx = (int)floorf(minx) >> 2;
    pr->max_tx = (int)ceilf(maxx)  >> 2;
    pr->min_ty = (int)floorf(miny) >> 2;
    pr->max_ty = (int)ceilf(maxy)  >> 2;
    pr->tex_idx = tex_idx;
    pr->atlas_grp = atlas_grp;
    /* Authentic DOOM distance light falloff + muzzle flash boost! */
    int ll = (int)light_lvl;
    if (g->muzzle_t > 0.02f && ll < 4) ll++;
    if (zavg > 18.0f && ll > 0) ll--;
    if (zavg > 38.0f && ll > 0) ll--;
    pr->light_lvl = (uint8_t)ll;
    (*n_prims)++;
}

static int cmp_spr_back_to_front(const void *a, const void *b) {
    const DoomSpriteInst *sa = (const DoomSpriteInst *)a, *sb = (const DoomSpriteInst *)b;
    if (sa->is_weapon != sb->is_weapon) return sa->is_weapon - sb->is_weapon;
    return (sa->z_log < sb->z_log) ? 1 : ((sa->z_log > sb->z_log) ? -1 : 0);
}

static void build_mvp_rm(const DoomGame *g, float mvp_rm[16]) {
    float aspect = (float)NVDOOM_W / (float)NVDOOM_H;
    float fovy = 72.0f * (float)(M_PI / 180.0);
    float f = 1.0f / tanf(fovy * 0.5f);
    float zn = 0.12f, zf = 256.0f;

    /* Camera forward/right/up in Right-Handed OpenGL space (wx=x*S, wy=z*S, wz=-y*S) */
    float cp = cosf(g->pitch), sp = sinf(g->pitch);
    float fx = cosf(g->yaw) * cp, fy = sp, fz = -sinf(g->yaw) * cp;
    /* Right = normalize(forward x (0,1,0)) = (-fz, 0, fx) / hypot */
    float rl = hypotf(-fz, fx);
    float rx = -fz / rl, ry = 0.0f, rz = fx / rl;
    /* Up = right x forward */
    float ux = ry*fz - rz*fy, uy = rz*fx - rx*fz, uz = rx*fy - ry*fx;

    float ex = g->px * NVDOOM_SCALE;
    float ey = (g->pz + 41.0f + sinf(g->bob_phase) * 3.0f * g->bob_amp) * NVDOOM_SCALE;
    float ez = -g->py * NVDOOM_SCALE;

    float mv[16] = {
        rx,  ry,  rz, -(rx*ex + ry*ey + rz*ez),
        ux,  uy,  uz, -(ux*ex + uy*ey + uz*ez),
       -fx, -fy, -fz,  (fx*ex + fy*ey + fz*ez),
        0,   0,   0,    1
    };
    float pr[16] = {
        f / aspect, 0, 0, 0,
        0, f * 1.20f, 0, 0, /* Authentic DOOM 1.2x CRT vertical pixel-aspect ratio! */
        0, 0, (zf + zn) / (zn - zf), (2.0f * zf * zn) / (zn - zf),
        0, 0, -1.0f, 0
    };
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            float s = 0.0f;
            for (int k = 0; k < 4; k++) s += pr[r * 4 + k] * mv[k * 4 + c];
            mvp_rm[r * 4 + c] = s;
        }
}

void doom_game_render(DoomGame *g, double fps_ema, const NvmlInfo *nvml,
                      int vpu_1x1_mode, int max_ov_layers, int show_zbuf,
                      uint8_t **out_y, uint8_t **out_uv, DoomStats *out_stats) {
    double t_start = game_now_s();
    DoomStats st; memset(&st, 0, sizeof(st));

    float mvp_rm[16];
    build_mvp_rm(g, mvp_rm);

    /* STAGE 1: 1080p NVENC ME-Only 3D Hardware Vertex Transform Shader! */
    double tv0 = game_now_s();
    doom_vs_transform(g->vs, g->mesh_ver, g->verts, g->v_cnt,
                      g->wad.map_cx, g->wad.map_cy, g->wad.map_cz,
                      mvp_rm, g->clip_buf, &st.verts_uniq, &st.nvenc_batches, &st.nvenc_mv_errs);
    double tv1 = game_now_s();
    st.nvenc_ms = (tv1 - tv0) * 1e3;
    st.verts_total = g->v_cnt;

    /* STAGE 2: Frustum Reject + Near-Plane Clip -> 1080p NVDEC VPU Primitives */
    uint32_t n_prims = 0;
    st.prims_sub = g->f_cnt;
    for (uint32_t fi = 0; fi < g->f_cnt; fi++) {
        const MeshFace *mf = &g->faces[fi];
        int nv = mf->nv;
        ClipV cv[4];
        int all_out_l = 1, all_out_r = 1, all_out_b = 1, all_out_t = 1, all_behind = 1, all_in_w = 1;
        for (int k = 0; k < nv; k++) {
            uint32_t vi = mf->v0 + (uint32_t)k;
            const float *c = g->clip_buf[vi];
            cv[k] = (ClipV){ c[0], c[1], c[2], c[3], g->verts[vi].u, g->verts[vi].v };
            if (c[3] > 0.05f) all_behind = 0;
            if (c[3] < 0.12f) all_in_w = 0;
            if (c[0] >= -c[3]) all_out_l = 0;
            if (c[0] <=  c[3]) all_out_r = 0;
            if (c[1] >= -c[3]) all_out_b = 0;
            if (c[1] <=  c[3]) all_out_t = 0;
        }
        if (all_behind || all_out_l || all_out_r || all_out_b || all_out_t) continue;
        if (all_in_w) {
            push_vpu_poly(g, &n_prims, cv, nv, mf->tex_idx, mf->atlas_grp, mf->light_lvl);
        } else {
            ClipV cl[6];
            int nc = clip_poly_near(cv, nv, cl);
            if (nc == 3 || nc == 4) {
                push_vpu_poly(g, &n_prims, cl, nc, mf->tex_idx, mf->atlas_grp, mf->light_lvl);
            } else if (nc > 4) {
                for (int k = 1; k + 1 < nc; k++) {
                    ClipV tri[3] = { cl[0], cl[k], cl[k + 1] };
                    push_vpu_poly(g, &n_prims, tri, 3, mf->tex_idx, mf->atlas_grp, mf->light_lvl);
                }
            }
        }
    }
    st.prims_vis = n_prims;

    /* STAGE 3: Project DOOM World Sprites + Projectiles + FX + First-Person Weapon! */
    uint32_t n_spr = 0;
    int sab_enc = doom_vs_get_sabotage(g->vs);
    if (!sab_enc) {
        for (int i = 0; i < g->n_actors && n_spr < 240; i++) {
            const Actor *a = &g->actors[i];
            if (!a->active) continue;
            int sp = a->spr_idle;
            if (a->state == AS_DEAD || a->state == AS_EXPLODE) sp = (a->spr_dead >= 0) ? a->spr_dead : a->spr_idle;
            else if (a->state == AS_PAIN && a->spr_pain >= 0) sp = a->spr_pain;
            else if (a->state == AS_ATTACK && a->spr_atk >= 0) sp = a->spr_atk;
            else if (a->state == AS_CHASE && a->spr_walk >= 0 && ((int)(a->anim_t * 5.0f) & 1)) sp = a->spr_walk;
            else if (a->kind == ACT_BARREL && a->spr_walk >= 0 && ((int)(a->anim_t * 3.0f) & 1)) sp = a->spr_walk;
            if (sp < 0) continue;

            float wx = a->x * NVDOOM_SCALE, wz = -a->y * NVDOOM_SCALE;
            float wy_bot = a->z * NVDOOM_SCALE;
            float wy_top = (a->z + ((a->state == AS_DEAD) ? 18.0f : a->height)) * NVDOOM_SCALE;
            float cb[4], ct[4];
            for (int r = 0; r < 4; r++) {
                cb[r] = mvp_rm[r*4+0]*wx + mvp_rm[r*4+1]*wy_bot + mvp_rm[r*4+2]*wz + mvp_rm[r*4+3];
                ct[r] = mvp_rm[r*4+0]*wx + mvp_rm[r*4+1]*wy_top + mvp_rm[r*4+2]*wz + mvp_rm[r*4+3];
            }
            if (cb[3] < 0.25f) continue;
            float cx = (cb[0] / cb[3] * 0.5f + 0.5f) * (float)NVDOOM_W;
            float y_bot = (0.5f - cb[1] / cb[3] * 0.5f) * (float)NVDOOM_H;
            float y_top = (0.5f - ct[1] / ct[3] * 0.5f) * (float)NVDOOM_H;
            float sh = y_bot - y_top;
            if (sh < 6.0f || sh > 1400.0f) continue;
            const WadImage *im = &g->wad.spr_imgs[sp];
            float sw = sh * ((float)im->w / (float)(im->h > 0 ? im->h : 1));
            if (cx + sw * 0.5f < 0.0f || cx - sw * 0.5f >= (float)NVDOOM_W) continue;
            int asec = doom_wad_point_sector(&g->wad, a->x, a->y);
            uint8_t ll = light_to_bucket(g->wad.sec_light[asec], (a->state == AS_ATTACK || a->state == AS_EXPLODE) ? 64 : 0);
            g->spr_insts[n_spr++] = (DoomSpriteInst){
                sp, cx - sw * 0.5f, y_top, cx + sw * 0.5f, y_bot, doom_log_depth(cb[3]), ll, 0
            };
        }
        /* Flying projectiles & FX */
        for (int i = 0; i < NVDOOM_MAX_PROJ && n_spr < 248; i++) {
            const Projectile *p = &g->projs[i];
            if (!p->active) continue;
            int sp = (((int)(g->anim_t * 10.0f) & 1) && p->spr1 >= 0) ? p->spr1 : p->spr0;
            if (sp < 0) continue;
            float wx = p->x * NVDOOM_SCALE, wy = p->z * NVDOOM_SCALE, wz = -p->y * NVDOOM_SCALE;
            float cc[4];
            for (int r = 0; r < 4; r++) cc[r] = mvp_rm[r*4+0]*wx + mvp_rm[r*4+1]*wy + mvp_rm[r*4+2]*wz + mvp_rm[r*4+3];
            if (cc[3] < 0.25f) continue;
            float cx = (cc[0]/cc[3]*0.5f+0.5f)*(float)NVDOOM_W, cy = (0.5f-cc[1]/cc[3]*0.5f)*(float)NVDOOM_H;
            float sz = 420.0f / cc[3];
            g->spr_insts[n_spr++] = (DoomSpriteInst){ sp, cx-sz*0.5f, cy-sz*0.5f, cx+sz*0.5f, cy+sz*0.5f, doom_log_depth(cc[3]), 4, 0 };
        }
        for (int i = 0; i < NVDOOM_MAX_FX && n_spr < 252; i++) {
            const TempFx *fx = &g->fx[i];
            if (!fx->active || fx->spr < 0) continue;
            float wx = fx->x * NVDOOM_SCALE, wy = fx->z * NVDOOM_SCALE, wz = -fx->y * NVDOOM_SCALE;
            float cc[4];
            for (int r = 0; r < 4; r++) cc[r] = mvp_rm[r*4+0]*wx + mvp_rm[r*4+1]*wy + mvp_rm[r*4+2]*wz + mvp_rm[r*4+3];
            if (cc[3] < 0.25f) continue;
            float cx = (cc[0]/cc[3]*0.5f+0.5f)*(float)NVDOOM_W, cy = (0.5f-cc[1]/cc[3]*0.5f)*(float)NVDOOM_H;
            float sz = 280.0f / cc[3];
            g->spr_insts[n_spr++] = (DoomSpriteInst){ fx->spr, cx-sz*0.5f, cy-sz*0.5f, cx+sz*0.5f, cy+sz*0.5f, doom_log_depth(cc[3]), 4, 0 };
        }
    }

    /* First-person DOOM Weapon Viewmodel (100% 1x1-px hardware alpha cutout on R8/R9!) */
    if (g->health > 0 && n_spr < 255) {
        const char *wname = "PISGA0";
        if (g->weapon == 0)      wname = (g->muzzle_t > 0.01f) ? "PUNGB0" : "PUNGA0";
        else if (g->weapon == 1) wname = (g->muzzle_t > 0.01f) ? "PISGB0" : "PISGA0";
        else if (g->weapon == 2) wname = (g->muzzle_t > 0.01f) ? "SHTGB0" : "SHTGA0";
        else if (g->weapon == 3) wname = (g->muzzle_t > 0.01f) ? "CHGGB0" : "CHGGA0";
        int wsp = doom_wad_find_sprite(&g->wad, wname);
        if (wsp >= 0) {
            const WadImage *im = &g->wad.spr_imgs[wsp];
            float sw = (float)(im->w * 3);
            float sh = (float)(im->h * 3);
            if (sw > 300.0f) sw = 300.0f;
            if (sh > 212.0f) sh = 212.0f;
            /* Draw crisp 1:1 with 3x-upscaled R8/R9 weapon atlas right above STBAR (y=888)! */
            float bx = cosf(g->bob_phase * 0.5f) * 20.0f * g->bob_amp;
            float by = fabsf(sinf(g->bob_phase * 0.5f)) * 14.0f * g->bob_amp + (g->muzzle_t > 0.0f ? 14.0f : 0.0f);
            float x0 = (float)NVDOOM_W * 0.5f - sw * 0.5f + bx;
            float y1 = 892.0f + by;
            float y0 = y1 - sh;
            int psec = doom_wad_point_sector(&g->wad, g->px, g->py);
            uint8_t wll = (g->muzzle_t > 0.01f) ? 4 : light_to_bucket(g->wad.sec_light[psec], 24);
            g->spr_insts[n_spr++] = (DoomSpriteInst){ wsp, x0, y0, x0 + sw, y1, 0.5f, wll, 1 };
        }
    }
    if (n_spr > 1) qsort(g->spr_insts, n_spr, sizeof(DoomSpriteInst), cmp_spr_back_to_front);
    st.sprites_vis = n_spr;

    /* Populate live HUD + STBAR state (using steady-state prev_stats for NVDEC/AVX2 display!) */
    DoomHudState hud; memset(&hud, 0, sizeof(hud));
    hud.health = g->health; hud.armor = g->armor; hud.ammo = g->ammo;
    hud.weapon = g->weapon;
    for (int i = 0; i < 4; i++) hud.has_weapon[i] = g->has_weapon[i];
    for (int i = 0; i < 3; i++) hud.has_key[i] = g->has_key[i];
    hud.pain_flash = g->pain_flash; hud.bonus_flash = g->bonus_flash;
    hud.yaw_rad = g->yaw; hud.pitch_rad = g->pitch;
    hud.show_hud = 1;
    snprintf(hud.msg, sizeof(hud.msg), "%s", g->msg);

    const char *wep_names[4] = { "FIST", "PISTOL", "SHOTGUN", "CHAINGUN" };
    snprintf(hud.hud_line0, sizeof(hud.hud_line0),
             " NVDOOM-1080p [%s] %s | %.1f FPS | NVENC:%.1fms (%ub,%u err) | NVDEC:%.1fms (%u ops) | AVX2:%.1fms",
             g->wad.map_name, vpu_1x1_mode ? "VPU-1x1" : "FAST-4x4", fps_ema,
             st.nvenc_ms, st.nvenc_batches, st.nvenc_mv_errs,
             g->prev_stats.nvdec_ms, g->prev_stats.nvdec_ops, g->prev_stats.bin_ms + g->prev_stats.cavlc_ms);
    if (nvml && nvml->valid) {
        snprintf(hud.hud_line1, sizeof(hud.hud_line1),
                 " GA102: SM=%2d%% ENC=%2d%% DEC=%2d%% %dW %dC | P=%u/%u SPR=%u | KILLS:%d/%d | WEP:%s%s%s",
                 nvml->sm_pct, nvml->enc_pct, nvml->dec_pct, nvml->power_w, nvml->temp_c,
                 st.prims_vis, st.prims_sub, st.sprites_vis, g->kills, g->total_monsters,
                 wep_names[g->weapon], show_zbuf ? " [ZBUF-R4]" : "",
                 (doom_vs_get_sabotage(g->vs) || doom_vpu_get_sabotage(g->vpu)) ? " !!SABOTAGE!!" : "");
    } else {
        snprintf(hud.hud_line1, sizeof(hud.hud_line1),
                 " POS:(%.0f,%.0f,%.0f) | P=%u/%u SPR=%u | KILLS:%d/%d | WEP:%s",
                 g->px, g->py, g->pz, st.prims_vis, st.prims_sub, st.sprites_vis,
                 g->kills, g->total_monsters, wep_names[g->weapon]);
    }
    snprintf(hud.hud_line2, sizeof(hud.hud_line2),
             " WASD+Mouse LMB:Fire E/Spc:Door/Use 1-4:Weapon Shift:Run R:1x1/Fast Z:ZBuf F5/F6:Map G:God V/N:Sabotage");

    /* STAGE 4: 1080p NVDEC VPU-Stencil 1x1 + Hardware Alpha-Cutout Sprites + STBAR HUD! */
    doom_vpu_render_frame(g->vpu, g->prims, n_prims, g->spr_insts, n_spr, &hud,
                          vpu_1x1_mode, max_ov_layers, show_zbuf, out_y, out_uv, &st);

    st.total_ms = (game_now_s() - t_start) * 1e3;
    g->prev_stats = st;
    if (out_stats) *out_stats = st;
}
