// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package schedulerwire defines the shared JSON-RPC payloads used to carry
// scheduler rankings through the broker to the inference proxies.
package schedulerwire

import (
	"cmp"
	"slices"
)

const (
	MethodTelemetry = "scheduler:telemetry"
	MaxGPUPressure  = 3
	// MaxNodeWeight bounds a node's configured speed weight so the
	// cross-multiplied comparisons in CompareCost cannot overflow.
	MaxNodeWeight = 1_000_000
	// MaxNodeSlots bounds a node's configured slot count for the same reason.
	MaxNodeSlots = 1_024
)

// NodeRank is one node's position in a node-wide workload and GPU-pressure
// ranking.
type NodeRank struct {
	ID          string `json:"id"`
	Pending     int    `json:"pending"`
	GPUPressure int    `json:"gpuPressure"`
	Rank        int    `json:"rank"`
	// Weight is the node's relative speed: the work it completes per unit of
	// time when busy, in any unit as long as every node uses the same one
	// (tokens per second with all parallel slots full is the natural choice).
	// Zero means "not configured". The scheduler either leaves every node at
	// zero or gives every node a positive weight, so consumers never compare a
	// weighted node against an unweighted one. Omitted when zero, which keeps
	// the payload identical to the unweighted one for older peers.
	Weight int `json:"weight,omitempty"`
	// Slots is how many requests the node's engine runs at the same time; a
	// request beyond that waits in the engine's queue. Zero means "not
	// configured". As with Weight, the scheduler either leaves every node at
	// zero or gives every node a positive count. Omitted when zero.
	Slots int `json:"slots,omitempty"`
}

// NodeLoad is what CompareCost needs to know about one node: the work already
// counted against it and its configured capacity.
type NodeLoad struct {
	Load   uint64
	Weight int
	Slots  int
}

// hasFreeSlot reports whether one more request would start at once instead of
// waiting. A node with no configured slot count never reports a free slot.
func (n NodeLoad) hasFreeSlot() bool {
	return n.Slots > 0 && n.Load < clampSlots(n.Slots)
}

// CompareCost orders two nodes for one new request. It returns a negative
// number when a is the better node, positive when b is, and zero on a tie.
//
//  1. A node with a free slot beats a node whose slots are all taken, however
//     fast the full node is. A request never waits in one node's queue while
//     another node could start it now, which is what keeps every GPU busy
//     under sustained load.
//  2. Between two nodes with a free slot, the faster slot wins: the lower
//     slots / weight, the time one request takes when the node is full.
//  3. Between two full nodes, the shorter estimated wait wins: the lower
//     (load + 1) / weight.
//
// A weight of zero or less counts as one. With no weights and no slots
// configured only rule 3 applies and reduces to a comparison of the two loads,
// which is the unweighted behavior. The divisions are done by
// cross-multiplication to stay in integers; weights and slots are clamped so
// the products cannot overflow.
func CompareCost(a, b NodeLoad) int {
	aFree, bFree := a.hasFreeSlot(), b.hasFreeSlot()
	switch {
	case aFree && !bFree:
		return -1
	case bFree && !aFree:
		return 1
	case aFree && bFree:
		return cmp.Compare(
			clampSlots(a.Slots)*clampWeight(b.Weight),
			clampSlots(b.Slots)*clampWeight(a.Weight),
		)
	default:
		return cmp.Compare(
			(a.Load+1)*clampWeight(b.Weight),
			(b.Load+1)*clampWeight(a.Weight),
		)
	}
}

func clampWeight(weight int) uint64 {
	switch {
	case weight <= 0:
		return 1
	case weight > MaxNodeWeight:
		return MaxNodeWeight
	default:
		return uint64(weight)
	}
}

func clampSlots(slots int) uint64 {
	switch {
	case slots <= 0:
		return 0
	case slots > MaxNodeSlots:
		return MaxNodeSlots
	default:
		return uint64(slots)
	}
}

// Priority is the payload accepted by a proxy's node/set-priority method.
// Ranks is optional so a newer broker can still drive an older nodes-only
// producer or consumer during a rolling upgrade.
type Priority struct {
	// Generation makes applying a snapshot idempotent, which matters because
	// applying one also clears the proxy's optimistic reservations.
	//
	// A node/set-priority call can time out after the proxy already applied it,
	// so the broker cannot distinguish "never arrived" from "already done" and
	// may redeliver. Without a version the redelivery would clear reservations
	// taken since the first apply — discarding exactly the dispatches the
	// scheduler has not yet seen. The proxy records the last generation it
	// applied and treats an equal one as an acknowledged no-op and an older one
	// as stale.
	//
	// Required, and greater than zero. A producer must mint a monotonic
	// generation per delivery; the proxy rejects zero at the RPC boundary and
	// ignores it thereafter.
	//
	// Zero used to mean "apply unconditionally", which reintroduced the very
	// undercount this field prevents: it cleared the reservations while
	// leaving the applied epoch untouched, so a reservation taken before the
	// snapshot still matched and released one taken after it.
	Generation uint64     `json:"generation,omitempty"`
	Nodes      []string   `json:"nodes"`
	Ranks      []NodeRank `json:"ranks,omitempty"`
}

// Clone returns an independently owned snapshot safe to cache across goroutines.
func (p Priority) Clone() Priority {
	return Priority{
		Generation: p.Generation,
		Nodes:      append([]string(nil), p.Nodes...),
		Ranks:      append([]NodeRank(nil), p.Ranks...),
	}
}

// SameRanking reports whether two snapshots carry the same node-wide ranking,
// ignoring Generation. The broker uses it to drop the scheduler's duplicate
// per-engine emission of one recompute before it mints a generation.
//
// Not reflect.DeepEqual: Snapshot and Clone normalize an empty slice to nil, so
// the two agree on every reachable value here, but DeepEqual would separate
// nil from empty if a producer ever sent one.
func (p Priority) SameRanking(other Priority) bool {
	return slices.Equal(p.Nodes, other.Nodes) && slices.Equal(p.Ranks, other.Ranks)
}

// EnginePriority is the schedule:priority notification emitted by the scheduler.
type EnginePriority struct {
	Engine string     `json:"engine"`
	Nodes  []string   `json:"nodes"`
	Ranks  []NodeRank `json:"ranks,omitempty"`
}

// Snapshot strips the engine routing key and returns an independently owned
// node/set-priority payload for the matching proxy.
func (p EnginePriority) Snapshot() Priority {
	return Priority{
		Nodes: append([]string(nil), p.Nodes...),
		Ranks: append([]NodeRank(nil), p.Ranks...),
	}
}
