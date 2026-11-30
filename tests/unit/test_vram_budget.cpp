// The VRAM budget (Day 59): how many KV pages fit, without a GPU.

#include <stdexcept>

#include <gtest/gtest.h>

#include "neuroserve/core/vram_budget.hpp"

namespace {

using neuroserve::core::describe;
using neuroserve::core::plan_kv_pool;
using neuroserve::core::VramBudget;

constexpr std::size_t kMiB = 1024 * 1024;
constexpr std::size_t kPage = 512 * 1024;  // 16 tokens x 32 KiB: Llama 3.2 1B FP16

TEST(VramBudget, ThePoolTakesTheFreeMemoryLessTheHeadroom) {
    // 2,300 MiB free, 512 MiB headroom: 1,788 MiB = 3,576 pages, one of them the pad page.
    const auto p = plan_kv_pool(2300 * kMiB, 512 * kMiB, kPage, 1, 64);
    EXPECT_EQ(p.pages, 3575);
    EXPECT_EQ(p.kv_bytes, 3576 * kPage);
    EXPECT_EQ(p.left_bytes, 2300 * kMiB - 3576 * kPage);
    EXPECT_GE(p.left_bytes, 512 * kMiB);
    EXPECT_LT(p.left_bytes, 512 * kMiB + kPage);  // within one page of the headroom
}

TEST(VramBudget, TheHeadroomIsLeftFree) {
    const auto none = plan_kv_pool(1000 * kMiB, 0, kPage, 0, 1);
    EXPECT_EQ(none.pages, 2000);
    EXPECT_EQ(none.left_bytes, 0u);
    const auto half = plan_kv_pool(1000 * kMiB, 500 * kMiB, kPage, 0, 1);
    EXPECT_EQ(half.pages, 1000);
}

TEST(VramBudget, TooLittleMemoryForOneFullSequenceIsRefused) {
    // 64 pages + the pad page = 32.5 MiB beyond the headroom; 30 MiB is not enough.
    EXPECT_THROW(plan_kv_pool(542 * kMiB, 512 * kMiB, kPage, 1, 64), std::runtime_error);
    EXPECT_EQ(plan_kv_pool(545 * kMiB, 512 * kMiB, kPage, 1, 64).pages, 65);
    EXPECT_THROW(plan_kv_pool(100 * kMiB, 512 * kMiB, kPage, 1, 64), std::runtime_error);  // less than the headroom
    try {
        plan_kv_pool(100 * kMiB, 512 * kMiB, kPage, 1, 64);
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("headroom"), std::string::npos) << e.what();
    }
    EXPECT_THROW(plan_kv_pool(100 * kMiB, 0, 0, 1, 64), std::invalid_argument);
}

TEST(VramBudget, TheTableNamesEveryLine) {
    VramBudget b;
    b.auto_sized = true;
    b.device_total_bytes = 6140 * kMiB;
    b.weights_bytes = 2357 * kMiB;
    b.headroom_bytes = 512 * kMiB;
    b.kv_pages = 3575;
    b.tokens_per_page = 16;
    b.kv_bytes = 3576 * kPage;
    const std::string t = describe(b);
    EXPECT_NE(t.find("KV pool sized from the free memory"), std::string::npos);
    EXPECT_NE(t.find("2357 MiB"), std::string::npos);
    EXPECT_NE(t.find("3575 pages of 16 tokens = 57200 tokens"), std::string::npos) << t;
    EXPECT_NE(t.find("headroom"), std::string::npos);
}

}  // namespace
