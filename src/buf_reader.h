#ifndef BUF_READER_H
#define BUF_READER_H

#include <stddef.h>
#include <stdint.h>

/*
 * Fixed-size buffered reader. The buffer is a single allocation whose
 * size is independent of the input, so a scan of N coordinates keeps
 * O(1) auxiliary memory instead of materializing the coordinate array.
 */
#define PLB_BUFFER_CAP (64 * 1024)

typedef struct {
    int fd;
    size_t start;
    size_t len;
    int eof;
    unsigned char data[PLB_BUFFER_CAP];
} BufReader;

int br_open(BufReader *br, const char *path);

/* Fills out exactly n bytes. Returns 1 on success, 0 on EOF with a
 * short read (truncated file), -1 on I/O error. */
int br_read_exact(BufReader *br, void *out, size_t n);

int br_close(BufReader *br);

#endif
