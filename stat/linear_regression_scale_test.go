package stat

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/floats/scalar"
)

// TestLinearRegressionLargeScale verifies that LinearRegression returns the
// correct finite coefficients for samples whose magnitudes are so large that
// forming x^2, x*y or the centered variance/covariance products overflows
// float64. The motivating case is a perfectly proportional sample scaled by
// 1e200: the direct sums of squares overflowed to +Inf and the slope was
// NaN for both origin modes.
func TestLinearRegressionLargeScale(t *testing.T) {
	const tol = 1e-12

	tests := []struct {
		name          string
		x, y          []float64
		weights       []float64
		origin        bool
		wantAlpha     float64
		wantBeta      float64
		wantExactZero bool // require alpha == 0 exactly (origin=true or exact proportionality)
	}{
		{
			name:      "proportional 1e200 unweighted free intercept",
			x:         []float64{1e200, 2e200},
			y:         []float64{2e200, 4e200},
			origin:    false,
			wantAlpha: 0,
			wantBeta:  2,
		},
		{
			name:          "proportional 1e200 unweighted origin",
			x:             []float64{1e200, 2e200},
			y:             []float64{2e200, 4e200},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      2,
			wantExactZero: true,
		},
		{
			name:      "proportional 1e200 weighted w=[1,3] free intercept",
			x:         []float64{1e200, 2e200},
			y:         []float64{2e200, 4e200},
			weights:   []float64{1, 3},
			origin:    false,
			wantAlpha: 0,
			wantBeta:  2,
		},
		{
			name:          "proportional 1e200 weighted w=[1,3] origin",
			x:             []float64{1e200, 2e200},
			y:             []float64{2e200, 4e200},
			weights:       []float64{1, 3},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      2,
			wantExactZero: true,
		},
		{
			name:      "mixed sign weighted w=[1,3] free intercept",
			x:         []float64{-1e200, 1e200},
			y:         []float64{-2e200, 2e200},
			weights:   []float64{1, 3},
			origin:    false,
			wantAlpha: 0,
			wantBeta:  2,
		},
		{
			name:          "mixed sign weighted w=[1,3] origin",
			x:             []float64{-1e200, 1e200},
			y:             []float64{-2e200, 2e200},
			weights:       []float64{1, 3},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      2,
			wantExactZero: true,
		},
		{
			// Two points determine the line through (-c, c) and (c, 2c).
			// With weights [1,3] the origin-constrained slope is
			// (-c^2 + 3*c*2c) / (c^2 + 3*c^2) = 5/4; the weights change
			// the answer versus the unweighted slope of 1/2.
			name:      "weighted non-proportional two points free intercept",
			x:         []float64{-1e200, 1e200},
			y:         []float64{1e200, 2e200},
			weights:   []float64{1, 3},
			origin:    false,
			wantAlpha: 1.5e200,
			wantBeta:  0.5,
		},
		{
			name:          "weighted non-proportional two points origin",
			x:             []float64{-1e200, 1e200},
			y:             []float64{1e200, 2e200},
			weights:       []float64{1, 3},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      1.25,
			wantExactZero: true,
		},
		{
			name:          "unweighted non-proportional two points origin",
			x:             []float64{-1e200, 1e200},
			y:             []float64{1e200, 2e200},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      0.5,
			wantExactZero: true,
		},
		{
			name:      "values near the float64 maximum free intercept",
			x:         []float64{1e308, 1.5e308},
			y:         []float64{1e308, 1.5e308},
			origin:    false,
			wantAlpha: 0,
			wantBeta:  1,
		},
		{
			name:          "values near the float64 maximum origin",
			x:             []float64{1e308, 1.5e308},
			y:             []float64{1e308, 1.5e308},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      1,
			wantExactZero: true,
		},
		{
			// Power-of-two scaling also keeps tiny values from underflowing
			// the squared sums to zero.
			name:      "tiny proportional scale free intercept",
			x:         []float64{1e-200, 2e-200},
			y:         []float64{2e-200, 4e-200},
			origin:    false,
			wantAlpha: 0,
			wantBeta:  2,
		},
		{
			name:          "tiny proportional scale origin",
			x:             []float64{1e-200, 2e-200},
			y:             []float64{2e-200, 4e-200},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      2,
			wantExactZero: true,
		},
		{
			// The smallest subnormal float range exercises the Ldexp fallback
			// in regressionScaledValues, where the power-of-two factor itself
			// would overflow. y = 2*x exactly at these magnitudes.
			name:      "smallest subnormal proportional free intercept",
			x:         []float64{math.SmallestNonzeroFloat64, 2 * math.SmallestNonzeroFloat64},
			y:         []float64{2 * math.SmallestNonzeroFloat64, 4 * math.SmallestNonzeroFloat64},
			origin:    false,
			wantAlpha: 0,
			wantBeta:  2,
		},
		{
			name:          "smallest subnormal proportional origin",
			x:             []float64{math.SmallestNonzeroFloat64, 2 * math.SmallestNonzeroFloat64},
			y:             []float64{2 * math.SmallestNonzeroFloat64, 4 * math.SmallestNonzeroFloat64},
			origin:        true,
			wantAlpha:     0,
			wantBeta:      2,
			wantExactZero: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			// Snapshot the inputs so the test can verify they are not mutated.
			xWant := append([]float64(nil), test.x...)
			yWant := append([]float64(nil), test.y...)
			var wWant []float64
			if test.weights != nil {
				wWant = append([]float64(nil), test.weights...)
			}

			alpha, beta := LinearRegression(test.x, test.y, test.weights, test.origin)
			if math.IsNaN(alpha) || math.IsInf(alpha, 0) || math.IsNaN(beta) || math.IsInf(beta, 0) {
				t.Fatalf("LinearRegression returned non-finite result: alpha=%v beta=%v", alpha, beta)
			}
			if !scalar.EqualWithinAbsOrRel(alpha, test.wantAlpha, tol, tol) {
				t.Errorf("alpha = %v, want %v", alpha, test.wantAlpha)
			}
			if !scalar.EqualWithinAbsOrRel(beta, test.wantBeta, tol, tol) {
				t.Errorf("beta = %v, want %v", beta, test.wantBeta)
			}
			if test.origin && alpha != 0 {
				t.Errorf("origin=true must return alpha exactly 0, got %v", alpha)
			}
			if test.wantExactZero && alpha != 0 {
				t.Errorf("alpha = %v, want exactly 0", alpha)
			}
			if !floats.Equal(test.x, xWant) {
				t.Error("LinearRegression modified x")
			}
			if !floats.Equal(test.y, yWant) {
				t.Error("LinearRegression modified y")
			}
			if !floats.Equal(test.weights, wWant) {
				t.Error("LinearRegression modified weights")
			}
		})
	}
}

// TestLinearRegressionScaleInvariance checks that a common scaling of all x
// and y values leaves the slope unchanged and scales the intercept by the
// same factor. It exercises weighted and unweighted fits, both intercept
// modes, mixed-sign x values and non-uniform positive weights, using a
// three-point data set with analytically known least-squares coefficients.
func TestLinearRegressionScaleInvariance(t *testing.T) {
	// For x=[-1,0,2], y=[0,1,1] and weights [1,3,2]:
	//
	//	weighted mean x = 1/2, weighted mean y = 5/6
	//	sum w (x-xbar)(y-ybar) = 3/2
	//	sum w (x-xbar)^2       = 15/2
	//
	// so the free-intercept fit is alpha = 11/15, beta = 1/5, while the
	// origin-constrained slope is sum(wxy)/sum(wx^2) = 4/9.
	smallX := []float64{-1, 0, 2}
	smallY := []float64{0, 1, 1}
	weights := []float64{1, 3, 2}

	const c = 1e200
	bigX := []float64{-c, 0, 2 * c}
	bigY := []float64{0, c, c}

	for _, weighted := range []bool{false, true} {
		var w []float64
		if weighted {
			w = weights
		}
		for _, origin := range []bool{false, true} {
			label := "unweighted"
			if weighted {
				label = "weighted"
			}
			if origin {
				label += "/origin"
			} else {
				label += "/free intercept"
			}

			alpha0, beta0 := LinearRegression(smallX, smallY, w, origin)
			alpha1, beta1 := LinearRegression(bigX, bigY, w, origin)

			if !scalar.EqualWithinAbsOrRel(beta1, beta0, 1e-12, 1e-12) {
				t.Errorf("%s: slope changed under common scaling: unscaled beta=%v scaled beta=%v", label, beta0, beta1)
			}
			if origin {
				if alpha1 != 0 {
					t.Errorf("%s: scaled origin alpha = %v, want exactly 0", label, alpha1)
				}
			} else if !scalar.EqualWithinAbsOrRel(alpha1, c*alpha0, 1e-10, 1e-10) {
				t.Errorf("%s: intercept did not scale by %v: unscaled alpha=%v scaled alpha=%v want~%v",
					label, c, alpha0, alpha1, c*alpha0)
			}
		}
	}

	alpha, beta := LinearRegression(bigX, bigY, weights, false)
	if !scalar.EqualWithinAbsOrRel(beta, 0.2, 1e-12, 1e-12) {
		t.Errorf("weighted scaled free-intercept beta = %v, want 0.2", beta)
	}
	if !scalar.EqualWithinAbsOrRel(alpha, c*11.0/15, 1e-12, 1e-12) {
		t.Errorf("weighted scaled free-intercept alpha = %v, want ~%v", alpha, c*11.0/15)
	}
	_, originBeta := LinearRegression(bigX, bigY, weights, true)
	if !scalar.EqualWithinAbsOrRel(originBeta, 4.0/9, 1e-12, 1e-12) {
		t.Errorf("weighted scaled origin beta = %v, want 4/9", originBeta)
	}

	// A non-power-of-two common factor must give the same slope as well.
	for _, factor := range []float64{1e100, 1e-100, 7.5e199} {
		scaledX := make([]float64, len(smallX))
		scaledY := make([]float64, len(smallY))
		for i := range smallX {
			scaledX[i] = factor * smallX[i]
			scaledY[i] = factor * smallY[i]
		}
		_, betaSmall := LinearRegression(smallX, smallY, weights, false)
		_, betaScaled := LinearRegression(scaledX, scaledY, weights, false)
		if !scalar.EqualWithinAbsOrRel(betaScaled, betaSmall, 1e-10, 1e-10) {
			t.Errorf("factor %v: beta = %v, want ~%v", factor, betaScaled, betaSmall)
		}
	}
}

// TestLinearRegressionLengthMismatchPanics checks that the input validation
// behavior is unchanged by the scaling rework.
func TestLinearRegressionLengthMismatchPanics(t *testing.T) {
	if !panics(func() {
		LinearRegression([]float64{1, 2}, []float64{1}, nil, false)
	}) {
		t.Error("LinearRegression did not panic for x/y length mismatch")
	}
	if !panics(func() {
		LinearRegression([]float64{1, 2}, []float64{1, 2}, []float64{1}, false)
	}) {
		t.Error("LinearRegression did not panic for x/weights length mismatch")
	}
	if !panics(func() {
		LinearRegression([]float64{1, 2}, []float64{1, 2}, []float64{1}, true)
	}) {
		t.Error("LinearRegression did not panic for origin=true x/weights length mismatch")
	}
}
