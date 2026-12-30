// SPDX-License-Identifier: Apache-2.0
// Form B spin-door runtime, shared declarations (WP15 part A).
//
// Every protocol constant comes from the GENERATED header ../formhp_door_protocol.h (single source:
// formhp_door.py DOOR_CONSTANTS). Nothing in this file or its users restates a number of the protocol.
// Protocol, templates and the deadline/abort rationale: see the docstring of formhp_door.py and
// (WP6), formhp-h-1025.md (WP15 part A).
//
// Templates (adopted, not copied): Basalt (jesdga95/basalt @ 5ef17e2, MIT) elementwise.cu
// doorbell_publish_value_kernel / doorbell_wait_kernel, dec_moe.cuh dm_abort / dm_wait_ge,
// remote_expert_opt.cu copy_cpu_rows; barlink_bar1_pipe_ext.py PIPE_WAIT_DATA (u64 absolute counters,
// deadline on every failed read, abort probe every PROBE_MASK+1 failed reads).
#ifndef FORMHP_DOOR_COMMON_H
#define FORMHP_DOOR_COMMON_H

#include <stdint.h>

#include "../formhp_door_protocol.h"

#ifdef __CUDACC__
#define FORMHP_HDI __host__ __device__ static inline
#else
#define FORMHP_HDI static inline
#endif

// Geometry of one door's payload slots. Must equal the Python MailboxLayout(max_rows, hidden, topk, nslot).
typedef struct FormhpDoorGeom {
    uint32_t max_rows;
    uint32_t hidden;
    uint32_t topk;
    uint32_t nslot;
} FormhpDoorGeom;

FORMHP_HDI FormhpDoorGeom formhp_geom_default(void)
{
    FormhpDoorGeom g;
    g.max_rows = FORMHP_DOOR_MAX_ROWS;
    g.hidden = FORMHP_DOOR_HIDDEN;
    g.topk = FORMHP_DOOR_TOPK;
    g.nslot = FORMHP_DOOR_NSLOT;
    return g;
}

FORMHP_HDI uint64_t formhp_geom_req_ids_off(const FormhpDoorGeom* g) { return formhp_req_ids_off(g->max_rows, g->hidden); }
FORMHP_HDI uint64_t formhp_geom_req_w_off(const FormhpDoorGeom* g) { return formhp_req_w_off(g->max_rows, g->hidden, g->topk); }
FORMHP_HDI uint64_t formhp_geom_req_trailer_off(const FormhpDoorGeom* g)
{
    return formhp_req_trailer_off(g->max_rows, g->hidden, g->topk);
}
FORMHP_HDI uint64_t formhp_geom_resp_trailer_off(const FormhpDoorGeom* g) { return formhp_resp_trailer_off(g->max_rows, g->hidden); }
FORMHP_HDI uint64_t formhp_geom_req_slot_off(const FormhpDoorGeom* g, uint64_t seq)
{
    return formhp_req_slot_off(seq, g->max_rows, g->hidden, g->topk, g->nslot);
}
FORMHP_HDI uint64_t formhp_geom_resp_slot_off(const FormhpDoorGeom* g, uint64_t seq)
{
    return formhp_resp_slot_off(seq, g->max_rows, g->hidden, g->topk, g->nslot);
}
FORMHP_HDI uint64_t formhp_geom_total_bytes(const FormhpDoorGeom* g)
{
    return formhp_door_total_bytes(g->max_rows, g->hidden, g->topk, g->nslot);
}

// A slot's trailer line holds (n_rows, stamp) as two u64 words; stamp == the seq the slot was written for.
#define FORMHP_TRAILER_NROWS_WORD 0
#define FORMHP_TRAILER_STAMP_WORD 1

// One protocol word. `unsigned long long` (not uint64_t = unsigned long) because CUDA's atomicCAS family takes it.
typedef unsigned long long formhp_word_t;

// The control words of a door that the GPU kernels and the poller touch.
FORMHP_HDI formhp_word_t* formhp_door_req_word(uint8_t* door) { return (formhp_word_t*) (door + FORMHP_DOOR_OFF_REQ); }
FORMHP_HDI formhp_word_t* formhp_door_done_word(uint8_t* door) { return (formhp_word_t*) (door + FORMHP_DOOR_OFF_DONE); }
FORMHP_HDI formhp_word_t* formhp_door_beat_word(uint8_t* door) { return (formhp_word_t*) (door + FORMHP_DOOR_OFF_BEAT); }
FORMHP_HDI formhp_word_t* formhp_door_diag(uint8_t* door) { return (formhp_word_t*) (door + FORMHP_DOOR_OFF_DIAG); }

FORMHP_HDI uint64_t formhp_first_of_round(uint64_t seq, uint64_t layers_per_round)
{
    return (seq - 1u) % layers_per_round == 0u;
}

#endif  // FORMHP_DOOR_COMMON_H
