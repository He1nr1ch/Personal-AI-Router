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

// nodeWeightsFile is the on-disk shape:
//
//	{"weights": {"<hostUuid>": 176, "<hostUuid>": 55}}
//
// A weight is the node's relative speed — the work it completes per unit of
// time when busy. Any unit works as long as every node uses the same one;
// tokens per second with all parallel slots full is the natural choice.
type nodeWeightsFile struct {
	Weights map[string]int `json:"weights"`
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

	var weights map[string]int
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
		weights = parsed
	}

	m.mu.Lock()
	m.weightsStamp = stamp
	m.weights = weights
	m.mu.Unlock()
	slog.Info("node weights loaded", "path", path, "nodes", len(weights))
	return true
}

// parseNodeWeights decodes the weights file. Entries that are not a positive
// number are dropped rather than failing the whole file; weights above the
// wire maximum are clamped to it.
func parseNodeWeights(data []byte) (map[string]int, error) {
	var file nodeWeightsFile
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, err
	}
	weights := make(map[string]int, len(file.Weights))
	for id, weight := range file.Weights {
		if id == "" || weight <= 0 {
			slog.Warn("node weight ignored", "node", id, "weight", weight)
			continue
		}
		weights[id] = min(weight, schedulerwire.MaxNodeWeight)
	}
	return weights, nil
}

// discoveredWeightFloor returns the lowest weight configured for a discovered
// node, or zero when none of them has one. Zero means the ranking is
// unweighted. Otherwise a discovered node missing from the file is ranked at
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
