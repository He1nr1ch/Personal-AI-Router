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
		name            string
		loadA           uint64
		weightA         int
		loadB           uint64
		weightB         int
		want            int
		wantExplanation string
	}{
		{"unweighted lower load is cheaper", 1, 0, 2, 0, -1, "2 < 3"},
		{"unweighted higher load is dearer", 4, 0, 2, 0, 1, "5 > 3"},
		{"unweighted equal loads tie", 2, 0, 2, 0, 0, "3 == 3"},
		{"idle fast node beats idle slow node", 0, 176, 0, 41, -1, "1/176 < 1/41"},
		{"loaded fast node still beats idle slow node", 2, 176, 0, 41, -1, "3/176 < 1/41"},
		{"overloaded fast node loses to idle slow node", 4, 176, 0, 41, 1, "5/176 > 1/41"},
		{"proportional load and weight tie", 1, 100, 0, 50, 0, "2/100 == 1/50"},
		{"negative weight counts as one", 0, -5, 0, 1, 0, "1/1 == 1/1"},
		{"weight above the maximum is clamped", 0, MaxNodeWeight * 4, 0, MaxNodeWeight, 0, "clamped to equal"},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			got := CompareCost(test.loadA, test.weightA, test.loadB, test.weightB)
			assert.Equal(t, test.want, got, test.wantExplanation)
		})
	}
}

func TestNodeRank_OmitsUnsetWeightFromEncoding(t *testing.T) {
	encoded, err := json.Marshal(NodeRank{ID: "a"})
	require.NoError(t, err, "marshal unweighted rank")
	assert.NotContains(t, string(encoded), `"weight"`, "an unweighted rank must encode exactly as before")
}
