// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package schedulerwire

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPriority_AcceptsLegacyNodesOnlyPayload(t *testing.T) {
	var got Priority
	require.NoError(t, json.Unmarshal([]byte(`{"nodes":["a","b"]}`), &got), "unmarshal nodes-only priority")
	assert.Equal(t, []string{"a", "b"}, got.Nodes)
	require.Empty(t, got.Ranks, "nodes-only ranks")

	encoded, err := json.Marshal(got)
	require.NoError(t, err, "marshal nodes-only priority")
	assert.NotContains(t, string(encoded), `"ranks"`, "nodes-only encoding unexpectedly included ranks")
}

func TestEnginePriority_RoundTripsGPUAwareRanks(t *testing.T) {
	want := EnginePriority{
		Engine: "ollama",
		Nodes:  []string{"b", "a"},
		Ranks: []NodeRank{
			{ID: "b", Pending: 1, GPUPressure: 0, Rank: 0},
			{ID: "a", Pending: 4, GPUPressure: 3, Rank: 1},
		},
	}
	encoded, err := json.Marshal(want)
	require.NoError(t, err, "marshal engine priority")
	assert.Contains(t, string(encoded), `"gpuPressure":3`, "encoded priority omitted gpuPressure")

	var got EnginePriority
	require.NoError(t, json.Unmarshal(encoded, &got), "unmarshal engine priority")
	assert.Equal(t, want, got, "round trip")
}

func TestPriorityCopies_DoNotShareBackingSlices(t *testing.T) {
	source := EnginePriority{
		Engine: "ollama",
		Nodes:  []string{"a"},
		Ranks:  []NodeRank{{ID: "a", Pending: 2}},
	}
	snapshot := source.Snapshot()
	clone := snapshot.Clone()

	source.Nodes[0] = "source-mutated"
	snapshot.Nodes[0] = "snapshot-mutated"
	source.Ranks[0].Pending = 9
	snapshot.Ranks[0].Pending = 8

	assert.Equal(t, "a", clone.Nodes[0], "clone changed through an aliased slice")
	assert.Equal(t, 2, clone.Ranks[0].Pending, "clone changed through an aliased slice")
}

func TestCompareCost_OrdersNodesByEstimatedTimeToFinish(t *testing.T) {
	cases := []struct {
		name string
		a, b NodeLoad
		want int
		why  string
	}{
		{"unweighted lower load is better", NodeLoad{Load: 1}, NodeLoad{Load: 2}, -1, "2 < 3"},
		{"unweighted higher load is worse", NodeLoad{Load: 4}, NodeLoad{Load: 2}, 1, "5 > 3"},
		{"unweighted equal loads tie", NodeLoad{Load: 2}, NodeLoad{Load: 2}, 0, "3 == 3"},
		{"idle fast node beats idle slow node", NodeLoad{Weight: 176}, NodeLoad{Weight: 41}, -1, "1/176 < 1/41"},
		{"loaded fast node still beats idle slow node", NodeLoad{Load: 2, Weight: 176}, NodeLoad{Weight: 41}, -1, "3/176 < 1/41"},
		{"overloaded fast node loses to idle slow node", NodeLoad{Load: 4, Weight: 176}, NodeLoad{Weight: 41}, 1, "5/176 > 1/41"},
		{"proportional load and weight tie", NodeLoad{Load: 1, Weight: 100}, NodeLoad{Weight: 50}, 0, "2/100 == 1/50"},
		{"negative weight counts as one", NodeLoad{Weight: -5}, NodeLoad{Weight: 1}, 0, "1/1 == 1/1"},
		{"weight above the maximum is clamped", NodeLoad{Weight: MaxNodeWeight * 4}, NodeLoad{Weight: MaxNodeWeight}, 0, "clamped to equal"},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			assert.Equal(t, test.want, CompareCost(test.a, test.b), test.why)
		})
	}
}

func TestCompareCost_PrefersNodeWithFreeSlot(t *testing.T) {
	fastFull := NodeLoad{Load: 3, Weight: 176, Slots: 3}
	slowFree := NodeLoad{Load: 2, Weight: 41, Slots: 3}

	assert.Equal(t, 1, CompareCost(fastFull, slowFree),
		"a request must not queue on a full node while another node has a free slot")
	assert.Equal(t, -1, CompareCost(slowFree, fastFull), "the comparison is symmetric")
}

func TestCompareCost_PrefersFasterSlotWhenBothNodesHaveOneFree(t *testing.T) {
	// Per-slot speed is weight / slots: 176/3 for the fast node, 55/2 for the
	// middle one. Load does not matter while a slot is free.
	fast := NodeLoad{Load: 2, Weight: 176, Slots: 3}
	mid := NodeLoad{Load: 0, Weight: 55, Slots: 2}

	assert.Equal(t, -1, CompareCost(fast, mid))
}

func TestCompareCost_OrdersFullNodesByEstimatedWait(t *testing.T) {
	fastFull := NodeLoad{Load: 3, Weight: 176, Slots: 3}
	midFull := NodeLoad{Load: 2, Weight: 55, Slots: 2}

	assert.Equal(t, -1, CompareCost(fastFull, midFull), "4/176 < 3/55")
}

func TestCompareCost_TreatsNodeWithoutSlotCountAsNeverFree(t *testing.T) {
	idleUnslotted := NodeLoad{Weight: 176}
	freeSlotted := NodeLoad{Load: 1, Weight: 41, Slots: 3}

	assert.Equal(t, 1, CompareCost(idleUnslotted, freeSlotted))
}

func TestNodeRank_OmitsUnsetWeightFromEncoding(t *testing.T) {
	encoded, err := json.Marshal(NodeRank{ID: "a"})
	require.NoError(t, err, "marshal unweighted rank")
	assert.NotContains(t, string(encoded), `"weight"`, "an unweighted rank must encode exactly as before")
}

func TestNodeRank_OmitsUnsetSlotsFromEncoding(t *testing.T) {
	encoded, err := json.Marshal(NodeRank{ID: "a"})
	require.NoError(t, err, "marshal rank without slots")
	assert.NotContains(t, string(encoded), `"slots"`, "a rank without slots must encode exactly as before")
}
