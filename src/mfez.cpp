#include "mfez.h"
#include "asserta.h"
#include "grid_data.h"

#include <cfloat>
#include <cmath>
#include <cstring>

static const double SIGMA_COMPOSITION = 0.0625;
static const double LOCAL_WEIGHT_FLOOR = 1e-6;

void MfezFeatures(double L, double fA, double fC, double fG, double fT, double *f)
{
	const double cg = fC * fG;
	const double at = fA * fT;
	const double gt = fG * fT;
	f[0] = 1.0;
	f[1] = fA;
	f[2] = fC;
	f[3] = fG;
	f[4] = cg;
	f[5] = at;
	f[6] = gt;
	f[7] = 1.0 / L;
	f[8] = cg * cg;
	f[9] = at * at;
	f[10] = gt * gt;
}

MfezModel::MfezModel()
{
	m_N = GRID_ROWS;
	asserta(m_N > 0);
	m_L.resize(m_N);
	m_fA.resize(m_N);
	m_fC.resize(m_N);
	m_fG.resize(m_N);
	m_fT.resize(m_N);
	m_n.resize(m_N);
	m_cmean.resize(m_N);
	m_csd.resize(m_N);
	m_features.resize(size_t(m_N) * MFEZ_NF);
	m_raw.resize(m_N);
	m_keep.resize(m_N);
	m_A.resize(size_t(m_N) * MFEZ_NF);
	m_B.resize(size_t(m_N) * 2);
	for (int i = 0; i < m_N; ++i)
	{
		const double *r = GRID_DATA[i];
		m_L[i] = r[0];
		m_fA[i] = r[1];
		m_fC[i] = r[2];
		m_fG[i] = r[3];
		m_fT[i] = r[4];
		m_n[i] = r[5];
		m_cmean[i] = r[6];
		m_csd[i] = r[7];
		asserta(m_L[i] > 0);
		MfezFeatures(m_L[i], m_fA[i], m_fC[i], m_fG[i], m_fT[i], &m_features[size_t(i) * MFEZ_NF]);
	}
}

MfezPrediction MfezModel::Predict(double L, double fA, double fC, double fG, double fT)
{
	asserta(L > 0);
	const double sigma_c2 = SIGMA_COMPOSITION * SIGMA_COMPOSITION;
	const double sigma_log_L = log(1.2);
	const double sigma_L2 = sigma_log_L * sigma_log_L;

	double max_raw = 0;
	for (int i = 0; i < m_N; ++i)
	{
		const double dA = m_fA[i] - fA;
		const double dC = m_fC[i] - fC;
		const double dG = m_fG[i] - fG;
		const double dT = m_fT[i] - fT;
		const double d2 = dA * dA + dC * dC + dG * dG + dT * dT;
		const double ll = log(m_L[i] / L);
		const double raw = m_n[i] * exp(-0.5 * (d2 / sigma_c2 + ll * ll / sigma_L2));
		m_raw[i] = raw;
		if (raw > max_raw)
			max_raw = raw;
	}

	const double threshold = max_raw * LOCAL_WEIGHT_FLOOR;
	int M = 0;
	for (int i = 0; i < m_N; ++i)
		if (m_raw[i] > threshold)
			m_keep[M++] = i;

	double coef_mean[MFEZ_NF];
	double coef_sd[MFEZ_NF];
	const int lda = m_N;
	for (int k = 0; k < M; ++k)
	{
		const int i = m_keep[k];
		const double w = sqrt(m_raw[i]);
		const double *f = &m_features[size_t(i) * MFEZ_NF];
		for (int j = 0; j < MFEZ_NF; ++j)
			m_A[size_t(j) * lda + k] = f[j] * w;
		m_B[k] = m_cmean[i] * w;
		m_B[size_t(lda) + k] = m_csd[i] * w;
	}
	LeastSquares2(M, MFEZ_NF, m_A.data(), m_B.data(), lda, coef_mean, coef_sd);

	double point[MFEZ_NF];
	MfezFeatures(L, fA, fC, fG, fT, point);
	double cmean = 0;
	double csd = 0;
	for (int j = 0; j < MFEZ_NF; ++j)
	{
		cmean += point[j] * coef_mean[j];
		csd += point[j] * coef_sd[j];
	}

	MfezPrediction p;
	p.pred_mean = cmean * L / 100.0;
	p.pred_sd = csd * L / 100.0;
	return p;
}

bool MfezModel::GetZ(double mfe, const MfezPrediction &p, double &z)
{
	z = 0;
	if (!(std::isfinite(mfe) && std::isfinite(p.pred_mean) && std::isfinite(p.pred_sd) && p.pred_sd > 0.0))
		return false;
	z = (mfe - p.pred_mean) / p.pred_sd;
	return std::isfinite(z);
}

// One-sided Jacobi SVD of the n x n matrix W (column-major, overwritten by
// U * diag(s)). V receives the right singular vectors (column-major).
static void JacobiSVD(int n, double *W, double *V)
{
	for (int i = 0; i < n * n; ++i)
		V[i] = 0;
	for (int i = 0; i < n; ++i)
		V[i * n + i] = 1;
	for (int sweep = 0; sweep < 100; ++sweep)
	{
		bool rotated = false;
		for (int p = 0; p < n - 1; ++p)
		{
			for (int q = p + 1; q < n; ++q)
			{
				double *wp = W + p * n;
				double *wq = W + q * n;
				double alpha = 0, beta = 0, gamma = 0;
				for (int i = 0; i < n; ++i)
				{
					alpha += wp[i] * wp[i];
					beta += wq[i] * wq[i];
					gamma += wp[i] * wq[i];
				}
				if (gamma == 0 || fabs(gamma) <= DBL_EPSILON * sqrt(alpha * beta))
					continue;
				rotated = true;
				const double zeta = (beta - alpha) / (2 * gamma);
				const double t = (zeta >= 0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1 + zeta * zeta));
				const double c = 1 / sqrt(1 + t * t);
				const double s = c * t;
				for (int i = 0; i < n; ++i)
				{
					const double a = wp[i];
					const double b = wq[i];
					wp[i] = c * a - s * b;
					wq[i] = s * a + c * b;
				}
				double *vp = V + p * n;
				double *vq = V + q * n;
				for (int i = 0; i < n; ++i)
				{
					const double a = vp[i];
					const double b = vq[i];
					vp[i] = c * a - s * b;
					vq[i] = s * a + c * b;
				}
			}
		}
		if (!rotated)
			break;
	}
}

void LeastSquares2(int M, int N, double *A, double *B, int lda, double *x0, double *x1)
{
	asserta(N > 0 && N <= MFEZ_NF);
	asserta(M >= 0 && M <= lda);
	for (int j = 0; j < N; ++j)
	{
		x0[j] = 0;
		x1[j] = 0;
	}
	if (M == 0)
		return;

	// Householder QR of A, reflections applied to both columns of B.
	// v for step k is stored in A[k.., k], diagonal of R in rdiag[k].
	double rdiag[MFEZ_NF];
	const int K = (M < N ? M : N);
	for (int k = 0; k < K; ++k)
	{
		double *ak = A + size_t(k) * lda;
		double scale = 0;
		for (int i = k; i < M; ++i)
			scale = fmax(scale, fabs(ak[i]));
		if (scale == 0)
		{
			rdiag[k] = 0;
			continue;
		}
		double norm2 = 0;
		for (int i = k; i < M; ++i)
		{
			const double t = ak[i] / scale;
			norm2 += t * t;
		}
		const double norm = scale * sqrt(norm2);
		const double alpha = (ak[k] >= 0 ? -norm : norm);
		ak[k] -= alpha;
		double vnorm2 = 0;
		for (int i = k; i < M; ++i)
			vnorm2 += ak[i] * ak[i];
		rdiag[k] = alpha;
		if (vnorm2 == 0)
			continue;
		for (int j = k + 1; j < N; ++j)
		{
			double *aj = A + size_t(j) * lda;
			double dot = 0;
			for (int i = k; i < M; ++i)
				dot += ak[i] * aj[i];
			const double tau = 2 * dot / vnorm2;
			for (int i = k; i < M; ++i)
				aj[i] -= tau * ak[i];
		}
		for (int j = 0; j < 2; ++j)
		{
			double *bj = B + size_t(j) * lda;
			double dot = 0;
			for (int i = k; i < M; ++i)
				dot += ak[i] * bj[i];
			const double tau = 2 * dot / vnorm2;
			for (int i = k; i < M; ++i)
				bj[i] -= tau * ak[i];
		}
	}

	// R is N x N (rows >= M are zero), c = first N rows of Q^T B.
	double R[MFEZ_NF * MFEZ_NF];
	double c[2][MFEZ_NF];
	for (int j = 0; j < N; ++j)
		for (int i = 0; i < N; ++i)
		{
			double v = 0;
			if (i < K)
			{
				if (i == j)
					v = rdiag[i];
				else if (i < j)
					v = A[size_t(j) * lda + i];
			}
			R[j * N + i] = v;
		}
	for (int j = 0; j < 2; ++j)
		for (int i = 0; i < N; ++i)
			c[j][i] = (i < M ? B[size_t(j) * lda + i] : 0.0);

	double V[MFEZ_NF * MFEZ_NF];
	JacobiSVD(N, R, V);

	double s[MFEZ_NF];
	double smax = 0;
	for (int j = 0; j < N; ++j)
	{
		double ss = 0;
		for (int i = 0; i < N; ++i)
			ss += R[j * N + i] * R[j * N + i];
		s[j] = sqrt(ss);
		smax = fmax(smax, s[j]);
	}
	const double rcond = DBL_EPSILON * (M > N ? M : N);
	const double cutoff = rcond * smax;
	for (int j = 0; j < N; ++j)
	{
		if (!(s[j] > cutoff))
			continue;
		// u_j = R[:, j] / s_j; x += v_j * (u_j . c) / s_j
		double d0 = 0, d1 = 0;
		for (int i = 0; i < N; ++i)
		{
			d0 += R[j * N + i] * c[0][i];
			d1 += R[j * N + i] * c[1][i];
		}
		const double s2 = s[j] * s[j];
		d0 /= s2;
		d1 /= s2;
		for (int i = 0; i < N; ++i)
		{
			x0[i] += V[j * N + i] * d0;
			x1[i] += V[j * N + i] * d1;
		}
	}
}
