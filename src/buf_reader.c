#define _POSIX_C_SOURCE 200809L

#include "buf_reader.h"

#include <fcntl.h>
#include <unistd.h>

int br_open(BufReader *br, const char *path)
{
    br->fd = open(path, O_RDONLY);
    if (br->fd < 0)
        return -1;
    br->start = 0;
    br->len = 0;
    br->eof = 0;
    return 0;
}

int br_read_exact(BufReader *br, void *out, size_t n)
{
    unsigned char *dst = (unsigned char *)out;

    while (n > 0) {
        if (br->start == br->len) {
            if (br->eof)
                return 0;
            ssize_t got = read(br->fd, br->data, PLB_BUFFER_CAP);
            if (got < 0)
                return -1;
            if (got == 0) {
                br->eof = 1;
                return 0;
            }
            br->start = 0;
            br->len = (size_t)got;
        }

        size_t avail = br->len - br->start;
        size_t take = n < avail ? n : avail;
        for (size_t i = 0; i < take; i++)
            dst[i] = br->data[br->start + i];
        br->start += take;
        dst += take;
        n -= take;
    }
    return 1;
}

int br_close(BufReader *br)
{
    if (br->fd < 0)
        return 0;
    int rc = close(br->fd);
    br->fd = -1;
    return rc;
}
