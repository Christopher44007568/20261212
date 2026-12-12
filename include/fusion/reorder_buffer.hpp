#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fusion/types.hpp"

namespace fusion {

class ReorderBuffer {
public:
    struct Slot {
        Observation observation{};
        bool occupied = false;
    };

    struct BufferState {
        uint64_t base = 0;
        uint64_t head = 0;
        std::vector<Slot> slots;
    };

    ReorderBuffer() = default;

    void configure(std::size_t window) {
        slots_.assign(window, Slot{});
        window_ = window;
        base_ = 0;
        head_ = 0;
    }

    void reset() {
        for (Slot& slot : slots_) slot.occupied = false;
        base_ = 0;
        head_ = 0;
    }

    RejectReason insert(const Observation& obs) {
        const uint64_t version = obs.version;
        if (window_ == 0) return RejectReason::OutOfWindow;
        if (version < head_) return RejectReason::DuplicateVersion;
        // A gap of window_ or more means every skipped version is permanently
        // missing. The caller drains force_pop_head() entries to make room.
        if (version >= head_ + window_) {
            return RejectReason::OutOfWindow;
        }

        const std::size_t index = static_cast<std::size_t>(version - base_) % window_;
        Slot& slot = slots_[index];
        if (slot.occupied && slot.observation.version == version) {
            return RejectReason::DuplicateVersion;
        }
        slot.occupied = true;
        slot.observation = obs;
        return RejectReason::Accepted;
    }

    // Emits one in-order version. A missing version is reported as a gap so
    // the engine can age it without applying an observation.
    bool pop(Observation& obs, bool& empty) {
        return force_pop_head(obs, empty);
    }

    // Forces the lowest in-order version out of the window even when it is a
    // missing gap. Used by the engine to make room before a blocking insert.
    bool force_pop_head(Observation& obs, bool& empty) {
        if (window_ == 0) return false;
        bool has_any = false;
        for (const Slot& slot : slots_) {
            if (slot.occupied) { has_any = true; break; }
        }
        if (!has_any) return false;
        const std::size_t index = static_cast<std::size_t>(head_ - base_) % window_;
        Slot& slot = slots_[index];
        if (slot.occupied && slot.observation.version == head_) {
            obs = slot.observation;
            empty = false;
            slot.occupied = false;
        } else {
            obs.version = head_;
            empty = true;
        }
        ++head_;
        if (head_ == base_ + window_) base_ = head_;
        return true;
    }

    bool empty() const {
        if (window_ == 0) return true;
        for (const Slot& slot : slots_) {
            if (slot.occupied) return false;
        }
        return true;
    }
    uint64_t head() const { return head_; }

    BufferState capture() const { return BufferState{base_, head_, slots_}; }

    void restore(const BufferState& state) {
        base_ = state.base;
        head_ = state.head;
        slots_ = state.slots;
        window_ = slots_.size();
        bool has_any = false;
        for (const Slot& slot : slots_) {
            if (slot.occupied) { has_any = true; break; }
        }
        if (!has_any) {
            base_ = 0;
            head_ = 0;
        }
    }

private:
    std::vector<Slot> slots_;
    std::size_t window_ = 0;
    uint64_t base_ = 0;
    uint64_t head_ = 0;
};

}  // namespace fusion
