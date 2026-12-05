#pragma once

#include <cstdio>
#include <cstdlib>

// Assert that is always checked, also in release builds.
#define asserta(expr) \
	do { \
		if (!(expr)) { \
			fprintf(stderr, "\n\n**ASSERT FAILED** %s:%d %s\n", __FILE__, __LINE__, #expr); \
			exit(1); \
		} \
	} while (0)
