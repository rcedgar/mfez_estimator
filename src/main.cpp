// mfez_estimator: predict RNAfold circular MFE Z-scores from length and base
// composition, without folding shuffled sequences. See README.md and mfez.h.

#include "asserta.h"
#include "mfez.h"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char *PROGRAM_NAME = "mfez_estimator";
static const char *PROGRAM_VERSION = "1.0";

// Short git hash of the source commit, set by bash/build.bash.
#ifndef GIT_HASH
#define GIT_HASH "unknown"
#endif

static void Usage(FILE *f)
{
	fprintf(f,
		"%s v%s.%s\n"
		"Predict RNAfold --circ MFE Z-scores from length and base composition.\n"
		"\n"
		"Usage:\n"
		"  %s --input IN.tsv --output OUT.tsv [--threads N]\n"
		"\n"
		"  --input FILE    Headerless TSV with 7 columns:\n"
		"                    label  length  MFE  NA  NC  NG  NT\n"
		"                  (NA..NT are base counts, MFE from RNAfold --circ).\n"
		"                  Use - for stdin.\n"
		"  --output FILE   TSV with header: label  MFE  length  Z\n"
		"                  Use - for stdout.\n"
		"  --threads N     Worker threads (default min(cores, 10)).\n"
		"  --version       Show version.\n"
		"  -h, --help      Show this help.\n"
		"\n"
		"Z = (MFE - pred_mean) / pred_sd, where pred_mean and pred_sd come from a\n"
		"local weighted least-squares fit to a hard-coded RNAfold shuffle grid.\n"
		"Z is blank if length <= 0, MFE is not finite, or pred_sd <= 0.\n",
		PROGRAM_NAME, PROGRAM_VERSION, GIT_HASH, PROGRAM_NAME);
}

static void CmdLineError(const char *msg, const char *arg = nullptr)
{
	Usage(stderr);
	fprintf(stderr, "\n\n**COMMAND LINE ERROR** %s%s%s\n", msg, arg ? " " : "", arg ? arg : "");
	exit(1);
}

static void Die(const char *fmt, const char *a = "", long b = 0)
{
	fprintf(stderr, "ERROR: ");
	fprintf(stderr, fmt, a, b);
	fprintf(stderr, "\n");
	exit(1);
}

// Read one line without the trailing \n or \r\n. Returns false at EOF.
static bool ReadLine(FILE *f, std::string &line)
{
	line.clear();
	char buf[4096];
	bool any = false;
	while (fgets(buf, sizeof(buf), f) != nullptr)
	{
		any = true;
		line.append(buf);
		if (!line.empty() && line.back() == '\n')
			break;
	}
	if (!any)
		return false;
	while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
		line.pop_back();
	return true;
}

static void SplitTabs(const std::string &s, std::vector<std::string> &fields)
{
	fields.clear();
	size_t start = 0;
	for (;;)
	{
		size_t tab = s.find('\t', start);
		if (tab == std::string::npos)
		{
			fields.push_back(s.substr(start));
			return;
		}
		fields.push_back(s.substr(start, tab - start));
		start = tab + 1;
	}
}

static bool ParseInt(const std::string &s, long long &v)
{
	if (s.empty())
		return false;
	errno = 0;
	char *end = nullptr;
	v = strtoll(s.c_str(), &end, 10);
	return errno == 0 && end == s.c_str() + s.size();
}

static bool ParseDouble(const std::string &s, double &v)
{
	if (s.empty())
		return false;
	char *end = nullptr;
	v = strtod(s.c_str(), &end);
	return end == s.c_str() + s.size();
}

struct Row
{
	std::string label;
	std::string mfe_text;
	std::string length_text;
	double L = 0;
	double f[4] = {0, 0, 0, 0};
	double mfe = 0;
	bool compute = false;
	bool have_z = false;
	double z = 0;
};

// Rows per thread in one batch. Rows are read and written by the main thread
// in input order; only Z is computed in parallel.
static const int ROWS_PER_THREAD = 4096;

static void ComputeRows(MfezModel *model, std::vector<Row> *rows, int n, std::atomic<int> *next)
{
	for (;;)
	{
		const int i = next->fetch_add(1);
		if (i >= n)
			return;
		Row &r = (*rows)[i];
		if (!r.compute)
			continue;
		MfezPrediction p = model->Predict(r.L, r.f[0], r.f[1], r.f[2], r.f[3]);
		r.have_z = MfezModel::GetZ(r.mfe, p, r.z);
	}
}

static int DefaultThreads()
{
	unsigned cores = std::thread::hardware_concurrency();
	if (cores == 0)
		cores = 1;
	return int(cores < 10 ? cores : 10);
}

int main(int argc, char **argv)
{
	const char *input_path = nullptr;
	const char *output_path = nullptr;
	int n_threads = DefaultThreads();
	if (argc <= 1)
	{
		Usage(stdout);
		return 0;
	}
	for (int i = 1; i < argc; ++i)
	{
		const char *a = argv[i];
		if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0 || strcmp(a, "-help") == 0)
		{
			Usage(stdout);
			return 0;
		}
		if (strcmp(a, "--version") == 0 || strcmp(a, "-version") == 0)
		{
			printf("%s v%s.%s\n", PROGRAM_NAME, PROGRAM_VERSION, GIT_HASH);
			return 0;
		}
		const bool is_input = (strcmp(a, "--input") == 0 || strcmp(a, "-input") == 0);
		const bool is_output = (strcmp(a, "--output") == 0 || strcmp(a, "-output") == 0);
		const bool is_threads = (strcmp(a, "--threads") == 0 || strcmp(a, "-threads") == 0);
		if (is_input || is_output || is_threads)
		{
			if (i + 1 >= argc)
				CmdLineError("missing value after", a);
			const char *v = argv[++i];
			if (is_input)
				input_path = v;
			else if (is_output)
				output_path = v;
			else
			{
				long long t = 0;
				if (!ParseInt(v, t) || t < 1 || t > 1024)
					CmdLineError("--threads must be an integer from 1 to 1024, got", v);
				n_threads = int(t);
			}
			continue;
		}
		CmdLineError("unknown argument", a);
	}
	if (input_path == nullptr)
		CmdLineError("--input is required");
	if (output_path == nullptr)
		CmdLineError("--output is required");

	const bool in_stdin = (strcmp(input_path, "-") == 0);
	const bool out_stdout = (strcmp(output_path, "-") == 0);
	FILE *fin = in_stdin ? stdin : fopen(input_path, "rb");
	if (fin == nullptr)
		Die("cannot read '%s'", input_path);
	FILE *fout = out_stdout ? stdout : fopen(output_path, "wb");
	if (fout == nullptr)
		Die("cannot write '%s'", output_path);

	// One model per thread: each has its own per-query workspace.
	std::vector<MfezModel> models(n_threads);
	const int batch_size = ROWS_PER_THREAD * n_threads;
	std::vector<Row> rows(batch_size);
	std::vector<std::thread> threads;
	threads.reserve(n_threads);

	fprintf(fout, "label\tMFE\tlength\tZ\n");

	std::string line;
	std::vector<std::string> fields;
	long line_number = 0;
	long n_rows = 0;
	long n_scored = 0;
	bool eof = false;
	while (!eof)
	{
		int n = 0;
		while (n < batch_size)
		{
			if (!ReadLine(fin, line))
			{
				eof = true;
				break;
			}
			++line_number;
			if (line.empty())
				continue;
			SplitTabs(line, fields);
			if (fields.size() != 7)
				Die("%s:%ld expected 7 columns", input_path, line_number);

			long long length = 0;
			long long counts[4] = {0, 0, 0, 0};
			double mfe = 0;
			bool ok = ParseInt(fields[1], length) && ParseDouble(fields[2], mfe);
			for (int k = 0; k < 4; ++k)
				ok = ok && ParseInt(fields[3 + k], counts[k]);
			if (!ok)
				Die("%s:%ld has a non-numeric length, MFE, or count", input_path, line_number);

			Row &r = rows[n++];
			r.label.swap(fields[0]);
			r.length_text.swap(fields[1]);
			r.mfe_text.swap(fields[2]);
			r.mfe = mfe;
			r.have_z = false;
			r.z = 0;
			r.compute = (length > 0 && std::isfinite(mfe));
			if (r.compute)
			{
				r.L = double(length);
				for (int k = 0; k < 4; ++k)
					r.f[k] = counts[k] / r.L;
			}
		}
		if (n == 0)
			break;
		n_rows += n;

		std::atomic<int> next(0);
		const int n_workers = (n_threads < n ? n_threads : n);
		if (n_workers == 1)
			ComputeRows(&models[0], &rows, n, &next);
		else
		{
			threads.clear();
			for (int t = 0; t < n_workers; ++t)
				threads.emplace_back(ComputeRows, &models[t], &rows, n, &next);
			for (std::thread &th : threads)
				th.join();
		}

		for (int i = 0; i < n; ++i)
		{
			const Row &r = rows[i];
			if (r.have_z)
			{
				++n_scored;
				fprintf(fout, "%s\t%s\t%s\t%.6g\n", r.label.c_str(), r.mfe_text.c_str(), r.length_text.c_str(), r.z);
			}
			else
				fprintf(fout, "%s\t%s\t%s\t\n", r.label.c_str(), r.mfe_text.c_str(), r.length_text.c_str());
		}
	}
	if (n_rows == 0)
		Die("no rows in %s", input_path);

	if (!in_stdin)
		fclose(fin);
	if (out_stdout)
		fflush(fout);
	else if (fclose(fout) != 0)
		Die("error writing '%s'", output_path);
	fprintf(stderr, "rows %ld\nscored %ld\nthreads %d\n", n_rows, n_scored, n_threads);
	return 0;
}
