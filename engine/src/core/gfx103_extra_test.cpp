// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/gfx103_extra_test.cpp - discrete RDNA2 (gfx1030 / gfx1031 / gfx1032) defaults and off switches (no GPU needed).
#include "strata/core/arch_defaults.hpp"
#include "strata/core/gfx103_extra.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset_var(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

static void put_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static bool has_kv(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t) if (kv.first == k && kv.second == v) return true;
    return false;
}

static void clear_all_gfx103_vars() {
    for (const auto& kv : strata::core::gfx103_discrete_exact_env("gfx1030", false, true, false)) unset_var(kv.first.c_str());
    unset_var("STRATA_GFX103_DEFAULTS");
    unset_var("STRATA_DEFAULTS");
}

int main() {
    using namespace strata::core;
    clear_all_gfx103_vars();

    // 1. Target matching: discrete RDNA2 (gfx1030, gfx1031, gfx1032, feature suffixes) only
    for (const char* g : {"gfx1030", "gfx1031", "gfx1032", "gfx1030:sramecc-:xnack-", "gfx1032:xnack-"}) {
        const auto ex_lin     = gfx103_discrete_exact_env(g, false, false, false);
        const auto ex_win     = gfx103_discrete_exact_env(g, false, true, false);
        const auto ex_win_mix = gfx103_discrete_exact_env(g, false, true, true);
#if !(defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP))
        CHECK(ex_lin.size() == 24);
        CHECK(ex_win.size() == 26);
        CHECK(ex_win_mix.size() == 25);
        CHECK(has_kv(ex_lin, "STRATA_ATTN_LANECELL", "1"));
#else
        CHECK(ex_lin.size() == 23);
        CHECK(ex_win.size() == 25);
        CHECK(ex_win_mix.size() == 24);
        CHECK(!has_kv(ex_lin, "STRATA_ATTN_LANECELL", "1"));
#endif
        CHECK(has_kv(ex_lin, "STRATA_GDN_HEAD", "1"));
        CHECK(has_kv(ex_lin, "STRATA_GDN_PP", "2"));
        CHECK(has_kv(ex_lin, "STRATA_EXPERT_V2", "1"));
        CHECK(has_kv(ex_lin, "STRATA_EXPERT_V2K", "1"));
        CHECK(has_kv(ex_lin, "STRATA_EXPDEC", "1"));
        CHECK(has_kv(ex_lin, "STRATA_HEAD_MIX_MULTI", "1"));
        CHECK(has_kv(ex_lin, "STRATA_SMALL_UNR", "3"));
        CHECK(has_kv(ex_lin, "STRATA_Q8_PACKED", "1"));
        CHECK(has_kv(ex_lin, "STRATA_Q6_PACKED", "1"));
        CHECK(has_kv(ex_lin, "STRATA_MMVF_ROWS", "1"));
        CHECK(!has_kv(ex_lin, "STRATA_VERIFY_ASYNC_LAUNCH", "1"));
        CHECK(has_kv(ex_win, "STRATA_VERIFY_ASYNC_LAUNCH", "1"));
        CHECK(has_kv(ex_win, "GPU_ENABLE_PAL_SDMA", "1"));
        CHECK(!has_kv(ex_win_mix, "STRATA_Q8_PACKED", "1"));
        CHECK(has_kv(ex_win_mix, "STRATA_Q6_PACKED", "1"));
    }

    // Non-discrete-RDNA2 targets must get nothing
    for (const char* other : {"gfx1034", "gfx1035", "gfx1036", "gfx1100", "gfx1200", "gfx1201", "gfx906", "gfx10300", "", "sm_120"}) {
        CHECK(gfx103_discrete_exact_env(other, false, false, false).empty());
        CHECK(gfx103_discrete_exact_env(other, false, true, false).empty());
    }
    CHECK(gfx103_discrete_exact_env(nullptr, false, false, false).empty());

    // 2. Off switches: STRATA_DEFAULTS=026, STRATA_GFX103_DEFAULTS=0
    CHECK(gfx103_discrete_exact_env("gfx1032", true, false, false).empty());
    put_var("STRATA_GFX103_DEFAULTS", "0");
    CHECK(gfx103_discrete_exact_env("gfx1032", false, true, false).empty());
    unset_var("STRATA_GFX103_DEFAULTS");

    // 3. apply_arch_defaults integration: discrete vs integrated, user override preservation, mixed_with_gfx12
    clear_all_gfx103_vars();
    put_var("STRATA_EXPDEC", "0");          // explicit user =0 must win
    CHECK(apply_arch_defaults("gfx1032", false, 0, true, false).empty());
    CHECK(std::string(std::getenv("STRATA_EXPDEC")) == "0");
    CHECK(std::getenv("STRATA_GDN_HEAD") != nullptr && std::string(std::getenv("STRATA_GDN_HEAD")) == "1");
    CHECK(std::getenv("STRATA_EXPERT_V2K") != nullptr && std::string(std::getenv("STRATA_EXPERT_V2K")) == "1");
    CHECK(std::getenv("STRATA_Q8_PACKED") != nullptr && std::string(std::getenv("STRATA_Q8_PACKED")) == "1");

    clear_all_gfx103_vars();
    apply_arch_defaults("gfx1032", false, 0, true, true);
    CHECK(std::getenv("STRATA_Q8_PACKED") == nullptr);
    CHECK(std::getenv("STRATA_GDN_HEAD") != nullptr && std::string(std::getenv("STRATA_GDN_HEAD")) == "1");

    // Integrated == true on gfx1032 must NOT apply discrete RDNA2 table
    clear_all_gfx103_vars();
    apply_arch_defaults("gfx1032", true, 0, true, false);
    CHECK(std::getenv("STRATA_EXPERT_V2K") == nullptr);
    CHECK(std::getenv("STRATA_GDN_HEAD") == nullptr);

    clear_all_gfx103_vars();
    if (fails == 0) std::printf("gfx103_extra_test: OK\n");
    return fails == 0 ? 0 : 1;
}
