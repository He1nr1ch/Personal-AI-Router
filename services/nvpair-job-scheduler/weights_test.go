// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// reportUtilization feeds one fresh GPU utilization sample for each node.
func reportUtilization(m *Manager, at time.Time, utilization uint32, ids ...string) {
	for _, id := range ids {
		m.applyTelemetryAt(noderec.NodeTelemetry{
			HostUUID:          id,
			GPUUtilizationPct: utilization,
			TelemetryValid:    true,
		}, at)
	}
}

func weightOf(ranks []NodeRank, id string) int {
	for _, rank := range ranks {
		if rank.ID == id {
			return rank.Weight
		}
	}
	return -1
}

// writeWeights writes a node weights file and returns its path.
func writeWeights(t *testing.T, dir, content string) string {
	t.Helper()
	path := filepath.Join(dir, nodeWeightsFileName)
	require.NoError(t, os.WriteFile(path, []byte(content), 0o600), "write weights file")
	return path
}

func TestRank_LeavesWeightsUnsetWhenNoneAreConfigured(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a", "b"})

	_, ranks := m.rank()

	assert.Zero(t, weightOf(ranks, "a"), "unweighted ranks must not carry a weight (%v)", ranks)
	assert.Zero(t, weightOf(ranks, "b"), "unweighted ranks must not carry a weight (%v)", ranks)
}

func TestRank_OrdersIdleNodesFastestFirstWhenWeighted(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := mgrWith(nopRW{}, []string{"fast", "mid", "slow"})
	m.weights = map[string]int{"fast": 176, "mid": 55, "slow": 41}
	reportUtilization(m, now, 0, "fast", "mid", "slow")

	order, _ := m.rankAt(now)

	assertStrs(t, order, []string{"fast", "mid", "slow"})
}

// A fast node stays first until its queue outweighs its speed: three requests
// on a node 3.2 times faster than the next one make a fourth finish later there
// (4/176) than a first request on the next node (1/55).
func TestRank_MovesPastFastNodeOnceItsQueueOutweighsItsSpeed(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := mgrWith(nopRW{}, []string{"fast", "mid", "slow"},
		wl("1", "ollama", "running", "x", "fast"),
		wl("2", "ollama", "running", "x", "fast"),
		wl("3", "ollama", "queued", "x", "fast"),
	)
	m.weights = map[string]int{"fast": 176, "mid": 55, "slow": 41}
	reportUtilization(m, now, 0, "fast", "mid", "slow")

	order, _ := m.rankAt(now)

	assertStrs(t, order, []string{"mid", "fast", "slow"})
}

// A node missing from the file is assumed to be as slow as the slowest node
// that is listed, never faster.
func TestRank_GivesUnlistedNodeTheSlowestConfiguredWeight(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"listed-fast", "listed-slow", "unlisted"})
	m.weights = map[string]int{"listed-fast": 176, "listed-slow": 41}

	_, ranks := m.rank()

	assert.Equal(t, 41, weightOf(ranks, "unlisted"), "ranks %v", ranks)
}

// A weight for a node that is not in the cluster must not switch weighting on.
func TestRank_IgnoresWeightsOfUndiscoveredNodes(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a", "b"})
	m.weights = map[string]int{"gone": 176}

	_, ranks := m.rank()

	assert.Zero(t, weightOf(ranks, "a"), "ranks %v", ranks)
	assert.Zero(t, weightOf(ranks, "b"), "ranks %v", ranks)
}

// A busy GPU on a node that is running PAIR's own request is explained by that
// request. Counting the pressure as well would charge the node twice.
func TestRank_ReportsNoGPUPressureForWeightedNodeWithPendingWork(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := mgrWith(nopRW{}, []string{"busy", "idle"},
		wl("1", "ollama", "running", "x", "busy"),
	)
	m.weights = map[string]int{"busy": 55, "idle": 55}
	reportUtilization(m, now, 100, "busy", "idle")

	_, ranks := m.rankAt(now)

	assert.Equal(t, 0, pressureOf(ranks, "busy"), "pressure caused by the node's own work, ranks %v", ranks)
	assert.Equal(t, 3, pressureOf(ranks, "idle"), "pressure from outside PAIR still counts, ranks %v", ranks)
}

func TestRank_KeepsGPUPressureForUnweightedNodeWithPendingWork(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := mgrWith(nopRW{}, []string{"busy"},
		wl("1", "ollama", "running", "x", "busy"),
	)
	reportUtilization(m, now, 100, "busy")

	_, ranks := m.rankAt(now)

	assert.Equal(t, 3, pressureOf(ranks, "busy"), "stock ranking is unchanged, ranks %v", ranks)
}

// The utilization average needs a few samples to fall after work ends, so the
// pressure stays attributed to that work for a grace period and counts again
// once the period is over.
func TestRank_CountsGPUPressureAgainAfterOwnWorkGraceEnds(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	m := mgrWith(nopRW{}, []string{"node"},
		wl("1", "ollama", "running", "x", "node"),
	)
	m.weights = map[string]int{"node": 55}
	reportUtilization(m, start, 100, "node")
	m.rankAt(start)
	clear(m.catalog) // the request finished

	withinGrace := start.Add(ownWorkPressureGrace / 2)
	reportUtilization(m, withinGrace, 100, "node")
	_, ranks := m.rankAt(withinGrace)
	assert.Equal(t, 0, pressureOf(ranks, "node"), "within the grace period, ranks %v", ranks)

	afterGrace := start.Add(ownWorkPressureGrace + time.Second)
	reportUtilization(m, afterGrace, 100, "node")
	_, ranks = m.rankAt(afterGrace)
	assert.Equal(t, 3, pressureOf(ranks, "node"), "after the grace period, ranks %v", ranks)
}

func TestReloadWeights_LoadsWeightsFromFile(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a", "b"})
	m.SetWeightsPath(writeWeights(t, t.TempDir(), `{"weights":{"a":176,"b":55}}`))

	changed := m.reloadWeights()

	assert.True(t, changed, "first load should report a change")
	_, ranks := m.rank()
	assert.Equal(t, 176, weightOf(ranks, "a"), "ranks %v", ranks)
	assert.Equal(t, 55, weightOf(ranks, "b"), "ranks %v", ranks)
}

func TestReloadWeights_PicksUpAnEditedFileWithoutRestart(t *testing.T) {
	dir := t.TempDir()
	m := mgrWith(nopRW{}, []string{"a"})
	m.SetWeightsPath(writeWeights(t, dir, `{"weights":{"a":176}}`))
	m.reloadWeights()

	// A different length changes the file's size, so the edit is seen even on a
	// filesystem with coarse modification times.
	writeWeights(t, dir, `{"weights":{"a":90000}}`)
	changed := m.reloadWeights()

	assert.True(t, changed, "an edited file should report a change")
	_, ranks := m.rank()
	assert.Equal(t, 90000, weightOf(ranks, "a"), "ranks %v", ranks)
}

func TestReloadWeights_ReportsNoChangeForAnUntouchedFile(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a"})
	m.SetWeightsPath(writeWeights(t, t.TempDir(), `{"weights":{"a":176}}`))
	m.reloadWeights()

	assert.False(t, m.reloadWeights(), "an unchanged file must not be reported as a change")
}

// A half-saved edit must not flip the cluster back to unweighted routing.
func TestReloadWeights_KeepsLastGoodWeightsWhenFileIsMalformed(t *testing.T) {
	dir := t.TempDir()
	m := mgrWith(nopRW{}, []string{"a"})
	m.SetWeightsPath(writeWeights(t, dir, `{"weights":{"a":176}}`))
	m.reloadWeights()

	writeWeights(t, dir, `{"weights":`)
	changed := m.reloadWeights()

	assert.False(t, changed, "a malformed file must not change the weights")
	_, ranks := m.rank()
	assert.Equal(t, 176, weightOf(ranks, "a"), "ranks %v", ranks)
}

func TestReloadWeights_ReturnsToUnweightedRankingWhenFileIsRemoved(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a"})
	path := writeWeights(t, t.TempDir(), `{"weights":{"a":176}}`)
	m.SetWeightsPath(path)
	m.reloadWeights()

	require.NoError(t, os.Remove(path), "remove weights file")
	changed := m.reloadWeights()

	assert.True(t, changed, "removing the file should report a change")
	_, ranks := m.rank()
	assert.Zero(t, weightOf(ranks, "a"), "ranks %v", ranks)
}

func TestReloadWeights_DoesNothingWithoutAPath(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a"})

	assert.False(t, m.reloadWeights())
}

func TestParseNodeWeights_DropsEntriesThatAreNotPositive(t *testing.T) {
	capacity, err := parseNodeWeights([]byte(`{"weights":{"good":55,"zero":0,"negative":-3},"slots":{"good":2,"zero":0}}`))

	require.NoError(t, err)
	assert.Equal(t, map[string]int{"good": 55}, capacity.weights)
	assert.Equal(t, map[string]int{"good": 2}, capacity.slots)
}

func TestParseNodeWeights_ClampsValuesAboveTheWireMaximum(t *testing.T) {
	capacity, err := parseNodeWeights([]byte(`{"weights":{"huge":2000000000},"slots":{"huge":5000}}`))

	require.NoError(t, err)
	assert.Equal(t, map[string]int{"huge": 1_000_000}, capacity.weights)
	assert.Equal(t, map[string]int{"huge": 1_024}, capacity.slots)
}

// A weights change alone must reach the proxies, or an edited file would not
// take effect until some workload happened to move.
func TestRecomputeAll_EmitsWhenOnlyTheWeightsChange(t *testing.T) {
	rw := &capRW{}
	dir := t.TempDir()
	m := mgrWith(rw, []string{"a", "b"})
	m.SetWeightsPath(filepath.Join(dir, nodeWeightsFileName))
	m.recomputeAll(false)
	emittedBefore := len(rw.priorities(t, "ollama"))

	writeWeights(t, dir, `{"weights":{"a":41,"b":176}}`)
	m.recomputeAll(false)

	priorities := rw.priorities(t, "ollama")
	require.Len(t, priorities, emittedBefore+1, "a weights change should emit one new snapshot")
	assertStrs(t, priorities[len(priorities)-1].Nodes, []string{"b", "a"})
}

func slotsOf(ranks []NodeRank, id string) int {
	for _, rank := range ranks {
		if rank.ID == id {
			return rank.Slots
		}
	}
	return -1
}

func TestRank_LeavesSlotsUnsetWhenNoneAreConfigured(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a", "b"})
	m.weights = map[string]int{"a": 176, "b": 55}

	_, ranks := m.rank()

	assert.Zero(t, slotsOf(ranks, "a"), "ranks %v", ranks)
	assert.Zero(t, slotsOf(ranks, "b"), "ranks %v", ranks)
}

// A node missing from the slots map is assumed to run one request at a time.
func TestRank_GivesUnlistedNodeOneSlot(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"listed", "unlisted"})
	m.slots = map[string]int{"listed": 3}

	_, ranks := m.rank()

	assert.Equal(t, 3, slotsOf(ranks, "listed"), "ranks %v", ranks)
	assert.Equal(t, 1, slotsOf(ranks, "unlisted"), "ranks %v", ranks)
}

// Three requests fill the fast node's three slots. The next request starts at
// once on a slower node instead of waiting in the fast node's queue, even
// though the fast node would still finish it sooner.
func TestRank_PutsNodeWithFreeSlotAheadOfFasterFullNode(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := mgrWith(nopRW{}, []string{"fast", "mid", "slow"},
		wl("1", "ollama", "running", "x", "fast"),
		wl("2", "ollama", "running", "x", "fast"),
		wl("3", "ollama", "running", "x", "fast"),
	)
	m.weights = map[string]int{"fast": 176, "mid": 55, "slow": 41}
	m.slots = map[string]int{"fast": 3, "mid": 2, "slow": 3}
	reportUtilization(m, now, 0, "fast", "mid", "slow")

	order, _ := m.rankAt(now)

	assertStrs(t, order, []string{"mid", "slow", "fast"})
}

// With a slot count and no weights, GPU pressure from a node's own request
// must still not take up one of its slots.
func TestRank_ReportsNoGPUPressureForSlottedNodeWithPendingWork(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := mgrWith(nopRW{}, []string{"busy"},
		wl("1", "ollama", "running", "x", "busy"),
	)
	m.slots = map[string]int{"busy": 3}
	reportUtilization(m, now, 100, "busy")

	_, ranks := m.rankAt(now)

	assert.Equal(t, 0, pressureOf(ranks, "busy"), "ranks %v", ranks)
}

func TestReloadWeights_LoadsSlotsFromFile(t *testing.T) {
	m := mgrWith(nopRW{}, []string{"a", "b"})
	m.SetWeightsPath(writeWeights(t, t.TempDir(), `{"weights":{"a":176,"b":55},"slots":{"a":3,"b":2}}`))

	m.reloadWeights()

	_, ranks := m.rank()
	assert.Equal(t, 3, slotsOf(ranks, "a"), "ranks %v", ranks)
	assert.Equal(t, 2, slotsOf(ranks, "b"), "ranks %v", ranks)
}
