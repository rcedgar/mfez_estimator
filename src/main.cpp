// mfez_estimator: predict RNAfold circular MFE Z-scores from length and base
// composition, without folding shuffled sequences. See README.md and mfez.h.

#include "asserta.h"
#include "mfez.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char *PROGRAM_NAME = "mfez_estimator";
static const char *PROGRAM_VERSION = "1.0";

static void Usage(FILE *f)
{
	fprintf(f,
		"%s v%s\n"
		"Predict RNAfold --circ MFE Z-scores from length and base composition.\n"
		"\n"
		"Usage:\n"
		"  %s --input IN.tsv --output OUT.tsv\n"
		"\n"
		"  --input FILE    Headerless TSV with 7 columns:\n"
		"                    label  length  MFE  NA  NC  NG  NT\n"
		"                  (NA..NT are base counts, MFE from RNAfold --circ).\n"
		"                  Use - for stdin.\n"
		"  --output FILE   TSV with header: label  MFE  length  Z\n"
		"                  Use - for stdout.\n"
		"  -h, --help      Show this help.\n"
		"\n"
		"Z = (MFE - pred_mean) / pred_sd, where pred_mean and pred_sd come from a\n"
		"local weighted least-squares fit to a hard-coded RNAfold shuffle grid.\n"
		"Z is blank if length <= 0, MFE is not finite, or pred_sd <= 0.\n",
		PROGRAM_NAME, PROGRAM_VERSION, PROGRAM_NAME);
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

int main(int argc, char **argv)
{
	const char *input_path = nullptr;
	const char *output_path = nullptr;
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
		const bool is_input = (strcmp(a, "--input") == 0 || strcmp(a, "-input") == 0);
		const bool is_output = (strcmp(a, "--output") == 0 || strcmp(a, "-output") == 0);
		if (is_input || is_output)
		{
			if (i + 1 >= argc)
				CmdLineError("missing value after", a);
			if (is_input)
				input_path = argv[++i];
			else
				output_path = argv[++i];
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

	MfezModel model;
	fprintf(fout, "label\tMFE\tlength\tZ\n");

	std::string line;
	std::vector<std::string> fields;
	long line_number = 0;
	long n_rows = 0;
	long n_scored = 0;
	while (ReadLine(fin, line))
	{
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
		++n_rows;

		double z = 0;
		bool have_z = false;
		if (length > 0 && std::isfinite(mfe))
		{
			const double L = double(length);
			MfezPrediction p = model.Predict(L, counts[0] / L, counts[1] / L, counts[2] / L, counts[3] / L);
			have_z = MfezModel::GetZ(mfe, p, z);
		}
		if (have_z)
		{
			++n_scored;
			fprintf(fout, "%s\t%s\t%s\t%.6g\n", fields[0].c_str(), fields[2].c_str(), fields[1].c_str(), z);
		}
		else
			fprintf(fout, "%s\t%s\t%s\t\n", fields[0].c_str(), fields[2].c_str(), fields[1].c_str());
	}
	if (n_rows == 0)
		Die("no rows in %s", input_path);

	if (!in_stdin)
		fclose(fin);
	if (out_stdout)
		fflush(fout);
	else if (fclose(fout) != 0)
		Die("error writing '%s'", output_path);
	fprintf(stderr, "rows %ld\nscored %ld\n", n_rows, n_scored);
	return 0;
}
