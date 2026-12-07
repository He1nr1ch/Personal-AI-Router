// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"errors"
	"io/fs"
	"log/slog"
	"os"
	"time"

	"nvpair-shared/schedulerwire"
)

// nodeWeightsFileName is the optional file, in the PAIR configuration
// directory, that tells the scheduler how fast each node is.
const nodeWeightsFileName = "node-weights.json"

// ownWorkPressureGrace is how long after a node last had pending work its GPU
// pressure is still attributed to that work. The utilization EWMA needs a few
// samples to fall back once the work ends, and until it has, the reading says
// nothing about load from outside PAIR.
const ownWorkPressureGrace = gpuTelemetryFreshness

// nodeWeightsFile is the on-disk shape. Both maps are optional and keyed by
// hostUuid:
//
//	{
//	  "weights": {"<hostUuid>": 176, "<hostUuid>": 55},
//	  "slots":   {"<hostUuid>": 3,   "<hostUuid>": 2}
//	}
//
// A weight is the node's relative speed — the work it completes per unit of
// time when busy. Any unit works as long as every node uses the same one;
// tokens per second with all parallel slots full is the natural choice.
//
// A slot count is how many requests the node's engine runs at the same time
// (Ollama's OLLAMA_NUM_PARALLEL, for example). A request beyond that waits in
// the engine's queue.
type nodeWeightsFile struct {
	Weights map[string]int `json:"weights"`
	Slots   map[string]int `json:"slots"`
}

// nodeCapacity is the validated content of the file.
type nodeCapacity struct {
	weights map[string]int
	slots   map[string]int
}

// weightsStamp identifies one version of the file, so an unchanged file is not
// parsed again on every recompute.
type weightsStamp struct {
	exists  bool
	modTime time.Time
	size    int64
}

// reloadWeights re-reads the weights file when it has changed on disk and
// reports whether the weights in use changed. A missing file means "no
// weights", which is the stock least-loaded ranking. An unreadable or
// malformed file keeps the weights already in use, so a half-saved edit
// cannot flip the cluster back to unweighted routing.
func (m *Manager) reloadWeights() bool {
	m.mu.Lock()
	path, previous := m.weightsPath, m.weightsStamp
	m.mu.Unlock()
	if path == "" {
		return false
	}

	var stamp weightsStamp
	info, err := os.Stat(path)
	switch {
	case err == nil:
		stamp = weightsStamp{exists: true, modTime: info.ModTime(), size: info.Size()}
	case errors.Is(err, fs.ErrNotExist):
		// stamp stays zero: no file.
	default:
		slog.Warn("node weights file not readable", "path", path, "err", err)
		return false
	}
	if stamp == previous {
		return false
	}

	var capacity nodeCapacity
	if stamp.exists {
		data, err := os.ReadFile(path)
		if err != nil {
			slog.Warn("node weights file not readable", "path", path, "err", err)
			return false
		}
		parsed, err := parseNodeWeights(data)
		if err != nil {
			slog.Warn("node weights file ignored", "path", path, "err", err)
			m.mu.Lock()
			m.weightsStamp = stamp // do not warn again until the file changes
			m.mu.Unlock()
			return false
		}
		capacity = parsed
	}

	m.mu.Lock()
	m.weightsStamp = stamp
	m.weights = capacity.weights
	m.slots = capacity.slots
	m.mu.Unlock()
	slog.Info("node weights loaded", "path", path,
		"weights", len(capacity.weights), "slots", len(capacity.slots))
	return true
}

// parseNodeWeights decodes the weights file. Entries that are not a positive
// number are dropped rather than failing the whole file; values above the wire
// maximum are clamped to it.
func parseNodeWeights(data []byte) (nodeCapacity, error) {
	var file nodeWeightsFile
	if err := json.Unmarshal(data, &file); err != nil {
		return nodeCapacity{}, err
	}
	return nodeCapacity{
		weights: positiveEntries("weight", file.Weights, schedulerwire.MaxNodeWeight),
		slots:   positiveEntries("slots", file.Slots, schedulerwire.MaxNodeSlots),
	}, nil
}

func positiveEntries(kind string, entries map[string]int, maximum int) map[string]int {
	out := make(map[string]int, len(entries))
	for id, value := range entries {
		if id == "" || value <= 0 {
			slog.Warn("node capacity entry ignored", "kind", kind, "node", id, "value", value)
			continue
		}
		out[id] = min(value, maximum)
	}
	return out
}

// discoveredWeightFloor returns the lowest weight configured for a discovered
// node, or zero when none of them has one. Otherwise a discovered node missing from the file is ranked at
// this floor: an unknown node is assumed to be as slow as the slowest known
// one, never faster. Caller holds m.mu.
func (m *Manager) discoveredWeightFloor() int {
	floor := 0
	for id := range m.nodes {
		if weight := m.weights[id]; weight > 0 && (floor == 0 || weight < floor) {
			floor = weight
		}
	}
	return floor
}

// discoveredSlotsConfigured reports whether any discovered node has a slot
// count. When one does, a discovered node missing from the file is ranked with
// a single slot: an unknown node is assumed to run one request at a time.
// Caller holds m.mu.
func (m *Manager) discoveredSlotsConfigured() bool {
	for id := range m.nodes {
		if m.slots[id] > 0 {
			return true
		}
	}
	return false
}
