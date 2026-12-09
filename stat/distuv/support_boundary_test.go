// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package distuv

import (
	"math"
	"testing"
)

// TestNonNegativeSupportBoundary checks the boundary behavior of distributions
// whose support is the non-negative real line. For any x < 0, including
// -Inf, the CDF must be exactly 0, the survival function exactly 1, the
// log-probability -Inf and the probability 0, and none of the methods may
// panic. NaN input propagates as NaN, matching the existing contract.
func TestNonNegativeSupportBoundary(t *testing.T) {
	t.Parallel()

	type boundaryDist struct {
		name     string
		cdf      func(float64) float64
		survival func(float64) float64
		logProb  func(float64) float64
		prob     func(float64) float64
	}

	dists := []boundaryDist{
		{
			name:     "F(2,5)",
			cdf:      F{D1: 2, D2: 5}.CDF,
			survival: F{D1: 2, D2: 5}.Survival,
			logProb:  F{D1: 2, D2: 5}.LogProb,
			prob:     F{D1: 2, D2: 5}.Prob,
		},
		{
			name:     "Chi(3)",
			cdf:      Chi{K: 3}.CDF,
			survival: Chi{K: 3}.Survival,
			logProb:  Chi{K: 3}.LogProb,
			prob:     Chi{K: 3}.Prob,
		},
		{
			name:     "ChiSquared(3)",
			cdf:      ChiSquared{K: 3}.CDF,
			survival: ChiSquared{K: 3}.Survival,
			logProb:  ChiSquared{K: 3}.LogProb,
			prob:     ChiSquared{K: 3}.Prob,
		},
		{
			name:     "LogNormal(0,1)",
			cdf:      LogNormal{Mu: 0, Sigma: 1}.CDF,
			survival: LogNormal{Mu: 0, Sigma: 1}.Survival,
			logProb:  LogNormal{Mu: 0, Sigma: 1}.LogProb,
			prob:     LogNormal{Mu: 0, Sigma: 1}.Prob,
		},
	}

	negativeXs := []float64{-1, math.Inf(-1), -0.5, -1e-12, -1e300}
	for _, d := range dists {
		d := d
		t.Run(d.name, func(t *testing.T) {
			t.Parallel()
			for _, x := range negativeXs {
				x := x
				if panics(func() { d.cdf(x) }) {
					t.Errorf("%s.CDF(%v) panicked", d.name, x)
				}
				if panics(func() { d.survival(x) }) {
					t.Errorf("%s.Survival(%v) panicked", d.name, x)
				}
				if panics(func() { d.logProb(x) }) {
					t.Errorf("%s.LogProb(%v) panicked", d.name, x)
				}
				if panics(func() { d.prob(x) }) {
					t.Errorf("%s.Prob(%v) panicked", d.name, x)
				}

				if got := d.cdf(x); got != 0 {
					t.Errorf("%s.CDF(%v) = %v, want 0", d.name, x, got)
				}
				if got := d.survival(x); got != 1 {
					t.Errorf("%s.Survival(%v) = %v, want 1", d.name, x, got)
				}
				if got := d.logProb(x); !math.IsInf(got, -1) {
					t.Errorf("%s.LogProb(%v) = %v, want -Inf", d.name, x, got)
				}
				if got := d.prob(x); got != 0 {
					t.Errorf("%s.Prob(%v) = %v, want 0", d.name, x, got)
				}
				if got := d.cdf(x) + d.survival(x); got != 1 {
					t.Errorf("%s CDF(%v)+Survival(%v) = %v, want 1", d.name, x, x, got)
				}
			}

			// NaN input keeps the original NaN-propagation contract.
			nan := math.NaN()
			for name, got := range map[string]float64{
				"CDF":      d.cdf(nan),
				"Survival": d.survival(nan),
				"LogProb":  d.logProb(nan),
				"Prob":     d.prob(nan),
			} {
				if !math.IsNaN(got) {
					t.Errorf("%s.%s(NaN) = %v, want NaN", d.name, name, got)
				}
			}
		})
	}
}

// TestNonNegativeSupportPositiveUnchanged checks that the sign fix does not
// alter the existing values on the support, including the value that the
// squared argument of Chi.CDF used to return at x = -1.
func TestNonNegativeSupportPositiveUnchanged(t *testing.T) {
	t.Parallel()

	// Chi(3).CDF(1) is the value previously returned by Chi(3).CDF(-1),
	// because the implementation squared x before evaluating the gamma CDF.
	chiCDFAtOne := Chi{K: 3}.CDF(1)
	if want := 0.19874804309879915; !scalarEqual(chiCDFAtOne, want) {
		t.Errorf("Chi(3).CDF(1) = %v, want %v", chiCDFAtOne, want)
	}

	checks := []struct {
		name          string
		cdf, survival func(float64) float64
		x             float64
		wantCDF       float64
		wantSurvival  float64
	}{
		{"F(2,5)", F{D1: 2, D2: 5}.CDF, F{D1: 2, D2: 5}.Survival, 1, 0.5687988496283078, 0.43120115037169215},
		{"Chi(3)", Chi{K: 3}.CDF, Chi{K: 3}.Survival, 1, 0.19874804309879915, 0.8012519569012009},
		{"ChiSquared(3)", ChiSquared{K: 3}.CDF, ChiSquared{K: 3}.Survival, 1, 0.19874804309879915, 0.8012519569012009},
		{"LogNormal(0,1)", LogNormal{Mu: 0, Sigma: 1}.CDF, LogNormal{Mu: 0, Sigma: 1}.Survival, 1, 0.5, 0.5},
	}
	for _, c := range checks {
		c := c
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			if got := c.cdf(c.x); !scalarEqual(got, c.wantCDF) {
				t.Errorf("%s.CDF(%v) = %v, want %v", c.name, c.x, got, c.wantCDF)
			}
			if got := c.survival(c.x); !scalarEqual(got, c.wantSurvival) {
				t.Errorf("%s.Survival(%v) = %v, want %v", c.name, c.x, got, c.wantSurvival)
			}
			if math.Abs(1-c.cdf(c.x)-c.survival(c.x)) > 1e-15 {
				t.Errorf("%s CDF/Survival not complementary at %v", c.name, c.x)
			}
			// The support endpoint x = 0 keeps its existing semantics.
			if got := c.cdf(0); got != 0 {
				t.Errorf("%s.CDF(0) = %v, want 0", c.name, got)
			}
			if got := c.survival(0); got != 1 {
				t.Errorf("%s.Survival(0) = %v, want 1", c.name, got)
			}
		})
	}
}

// scalarEqual reports whether a and b are equal to within a tight relative
// and absolute tolerance.
func scalarEqual(a, b float64) bool {
	return math.Abs(a-b) <= 1e-14*math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
}
