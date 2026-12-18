// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/gfx103_extra.hpp - bitwise-exact prompt & decode defaults for discrete RDNA2
// (gfx1030 RX 6800 / 6900, gfx1031 RX 6700 / 6750 XT, gfx1032 RX 6600 / 6700S), kept apart from
// arch_defaults.cpp's main table so every switch and off-switch can be verified independently.
//
// Off switches:
//   - STRATA_GFX103_DEFAULTS=0  turns off discrete RDNA2 defaults
//   - STRATA_DEFAULTS=026       restores v0.2.6 behaviour everywhere
//   - Any explicit NAME=0 / NAME=val set by the user always wins and is never overridden.
#pragma once

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

inline bool gfx103_defaults_disabled(bool defaults026) noexcept {
    if (defaults026) return true;
    const char* off = std::getenv("STRATA_GFX103_DEFAULTS");
    return off != nullptr && off[0] == '0';
}

/// Bitwise-exact prompt and decode switches for discrete RDNA2 (gfx1030 / gfx1031 / gfx1032).
/// `mixed_with_gfx12`: when a discrete gfx12 card shares the process, omit STRATA_Q8_PACKED=1 (global env switch
/// that regresses 2-col Q8_0 GEMV on gfx1200) while keeping the shared exact kernels that help both generations.
inline std::vector<std::pair<std::string, std::string>> gfx103_discrete_exact_env(
    const char* gcn_arch, bool defaults026, bool windows, bool mixed_with_gfx12) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_discrete_rdna2(gcn_arch)) return t;
    if (gfx103_defaults_disabled(defaults026)) return t;
    t = {
        // Prompt (bitwise-exact)
        {"STRATA_GDN_HEAD", "1"},
        {"STRATA_GDN_PP", "2"},
        {"STRATA_GDN_CONVL2", "1"},
        {"STRATA_GDN_NOY", "1"},
        {"STRATA_CVEC_FUSE", "1"},
        {"STRATA_PF_PAD", "1"},
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},
        // Decode (bitwise-exact)
        {"STRATA_Q6_PACKED", "1"},
        {"STRATA_MMVF_ROWS", "1"},
#if !(defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP))
        // not in the HIP Qwen4 (q4_lite) build (matches gfx11_extra.hpp)
        {"STRATA_ATTN_LANECELL", "1"},
#endif
        {"STRATA_ATTN_MERGE_V2", "1"},
        {"STRATA_EXPERT_V2", "1"},
        {"STRATA_EXPERT_V2K", "1"},
        {"STRATA_EXPDEC", "1"},
        {"STRATA_TSUM", "1"},
        {"STRATA_LFUSE", "1"},
        {"STRATA_GDN_SPLIT", "1"},
        {"STRATA_QFUSE", "1"},
        {"STRATA_PLE_BATCH", "1"},
        {"STRATA_HEAD_MIX_MULTI", "1"},
        {"STRATA_SMALL_UNR", "3"},
        {"STRATA_GR_Q32_G", "2"},
        {"STRATA_GR_Q8_PFS", "1"},
    };
    if (!mixed_with_gfx12) t.push_back({"STRATA_Q8_PACKED", "1"});
    if (windows) {
        t.push_back({"STRATA_VERIFY_ASYNC_LAUNCH", "1"});
        t.push_back({"GPU_ENABLE_PAL_SDMA", "1"});
    }
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx103_discrete_exact_env(
    const char* gcn_arch, bool windows, bool mixed_with_gfx12 = false) {
    return gfx103_discrete_exact_env(gcn_arch, strata::qwen_defaults_026(), windows, mixed_with_gfx12);
}

}  // namespace strata::core
