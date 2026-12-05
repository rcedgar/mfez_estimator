#pragma once

#include <vector>

// Local pairing-product fit of the RNAfold circular MFE null model.
//
// For one query (length L, base frequencies fA, fC, fG, fT), every grid row
// gets weight
//
//   n * exp(-0.5 * (||f - f_query||^2 / sigma_f^2 + log(L_grid/L)^2 / sigma_L^2))
//
// with sigma_f = 0.0625 (half the 0.125 composition step) and
// sigma_L = log(1.2) (one length step). Rows below 1e-6 of the largest weight
// are dropped. cmean and cstddev are fit by weighted least squares on the
// features below (same as numpy.linalg.lstsq with rcond=None), evaluated at
// the query, and scaled by L/100:
//
//   pred_mean = cmean_hat * L / 100
//   pred_sd   = cstddev_hat * L / 100
//   Z = (MFE - pred_mean) / pred_sd
//
// Features: 1, fA, fC, fG, fC*fG, fA*fT, fG*fT, 1/L,
//           (fC*fG)^2, (fA*fT)^2, (fG*fT)^2.

static const int MFEZ_NF = 11;

struct MfezPrediction
{
	double pred_mean = 0;
	double pred_sd = 0;
};

class MfezModel
{
public:
	MfezModel();

	// L > 0 required. Frequencies are counts / L.
	MfezPrediction Predict(double L, double fA, double fC, double fG, double fT);

	// Z for an MFE, or false if MFE, mean or sd is not finite or sd <= 0.
	static bool GetZ(double mfe, const MfezPrediction &p, double &z);

private:
	int m_N = 0;
	std::vector<double> m_L, m_fA, m_fC, m_fG, m_fT, m_n, m_cmean, m_csd;
	std::vector<double> m_features;	// m_N x MFEZ_NF, row-major

	// Per-query workspace, allocated once.
	std::vector<double> m_raw;
	std::vector<int> m_keep;
	std::vector<double> m_A;	// column-major, MaxRows x MFEZ_NF
	std::vector<double> m_B;	// column-major, MaxRows x 2
};

void MfezFeatures(double L, double fA, double fC, double fG, double fT, double *f);

// Least squares min ||A x - b|| for two right-hand sides, minimum-norm
// solution with singular values <= eps * max(M, N) * s_max treated as zero
// (numpy.linalg.lstsq with rcond=None). A is M x N column-major with leading
// dimension lda, B is M x 2 column-major with leading dimension lda. A and B
// are overwritten. x0 and x1 receive N coefficients each.
void LeastSquares2(int M, int N, double *A, double *B, int lda, double *x0, double *x1);
